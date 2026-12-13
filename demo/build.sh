#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${CONTENT_FILTER:?Point CONTENT_FILTER to a nonempty extended regular expression file for release checks}"
test -s "$CONTENT_FILTER"
mkdir -p site/data
cp index.html site/
cp -R css js site/
if [[ $# == 0 ]]; then
    python scripts/make_demo_data.py site/data
else
    cp "$1"/*.json site/data/
fi
node scripts/verify_js.mjs site/data
python - <<'PY'
from pathlib import Path
import json
site=Path("site")
allowed={"index.html","css/main.css","js/automata.js","js/main.js","data/MANIFEST.json","data/crosscheck.json"}
allowed.update("data/"+f for f in json.loads((site/"data/MANIFEST.json").read_text())["files"])
paths=list(site.rglob("*"))
assert not any(p.is_symlink() for p in paths)
assert {str(p.relative_to(site)) for p in paths if p.is_dir()}=={"css","js","data"}
assert {str(p.relative_to(site)) for p in paths if p.is_file()}==allowed
assert sum(p.stat().st_size for p in paths if p.is_file())<5_000_000
for p in site.rglob("*.json"):
    json.loads(p.read_text())
PY
status=0
grep -riEnf "$CONTENT_FILTER" site || status=$?
test "$status" = 1
