#!/usr/bin/env bash
set -euo pipefail
target=$(sed -nE 's/^version: ([0-9]+\.[0-9]+\.[0-9]+)$/\1/p' CITATION.cff)
[[ "$target" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]
range=HEAD
if previous=$(git describe --first-parent --tags --abbrev=0 --match 'v[0-9]*' --exclude "v$target" 2>/dev/null); then
    range="$previous..HEAD"
fi
echo "$target.dev$(git rev-list --first-parent --count "$range")"
