#!/usr/bin/env bash
set -euo pipefail
awk -v heading="## [$1] " '
/^## / { if (found) exit; found=index($0,heading)==1; next }
found { print; if (NF) content=1 }
END { if (!content) exit 1 }' docs/changelog.md
