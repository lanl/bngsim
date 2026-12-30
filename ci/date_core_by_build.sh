#!/usr/bin/env bash
# Give the installed _bngsim_core the date of the build that has just made it.
#
#   ci/date_core_by_build.sh [VENV]    (default: .venv)
#
# Run it right after `uv sync` builds bngsim from the checkout. uv (0.14) keeps
# one unpacked copy of each distinct wheel in its cache. When a build gives the
# same bytes as a copy that is there, uv installs that copy, with its old date.
# Two jobs of one run build the same bytes, so a job that starts after another
# has saved the uv cache gets a core older than its own checkout, and the
# suite's stale-binary guard (conftest.py) refuses to start. That stopped shard
# 2 of the Python suite on lanl/bngsim#2535. No option of `uv sync` avoids it:
# --reinstall-package and --link-mode copy install the old copy too.
#
# Only a core that carries this checkout's commit is dated. Any other keeps its
# date, and the guard's refusal. This never fails a job: the guard decides.
set -euo pipefail

venv=${1:-.venv}
commit=$(git rev-parse --short=12 HEAD)
found=0
while IFS= read -r core; do
  found=1
  if LC_ALL=C grep -qaF "$commit" "$core"; then
    touch "$core"
    echo "$core was built from $commit: dated now"
  else
    echo "::warning::$core does not carry this checkout's commit, $commit: its date is left as it is"
  fi
done < <(find "$venv" -path '*/site-packages/bngsim/_bngsim_core*' \( -name '*.so' -o -name '*.pyd' \))
[ "$found" = 1 ] || echo "::warning::no _bngsim_core under $venv"
