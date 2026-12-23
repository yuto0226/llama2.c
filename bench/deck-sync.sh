#!/usr/bin/env bash
# Copy the tree to the cluster for bench/deck.sh, with the comparison sources
# extracted from git, since the remote copy has no .git
set -eu
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p bench/.src
git show upstream/master:run.c > bench/.src/up.c
git show ce77ef4:run.c > bench/.src/before_kv.c
git show 7af7983:run.c > bench/.src/after_kv.c
rev=$(git rev-parse --short HEAD)
git diff --quiet HEAD -- run.c || rev="$rev+dirty"
echo "$rev" > bench/.src/rev
scripts/cluster.sh rsync -az run.c bench REMOTE:llama2-pp/
