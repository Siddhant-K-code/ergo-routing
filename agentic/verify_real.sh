#!/usr/bin/env bash
# Check a real task without a model. Runs on the laptop.
#
#   agentic/verify_real.sh real-576-hook-result-json
#
# Builds the work tree as run_task.sh does, checks that it cannot reach the fix commit, then grades it twice: at BASE
# with the hidden tests (must fail) and with the fix commit's non-test changes applied (must pass).
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
task=${1:?usage: verify_real.sh <real-task-dir>}
dir=$here/$task
[ -f "$dir/repo.env" ] || { echo "$task has no repo.env" >&2; exit 2; }

venv=${AGENTIC_VENV:-$HOME/.cache/ergo-agentic-venv}
[ -x "$venv/bin/pytest" ] || { python3 -m venv "$venv" && "$venv/bin/pip" install -q pytest; }
export PATH=$venv/bin:$PATH
# shellcheck source=real_lib.sh
. "$here/real_lib.sh"

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
real_setup "$dir" "$tmp"
ok=true
# check <label> <shell condition>
# shellcheck disable=SC2016
check() { if eval "$2"; then echo "  ok: $1"; else echo "  FAIL: $1"; ok=false; fi; }

echo "$task (issue #$ISSUE)"
check "HEAD is BASE" '[ "$(git -C "$work" rev-parse HEAD)" = "$BASE" ]'
check "no refs, remotes, FETCH_HEAD or alternates" \
  '[ -z "$(git -C "$work" for-each-ref)$(git -C "$work" remote)" ] && [ ! -e "$work/.git/FETCH_HEAD" ] && [ ! -s "$work/.git/objects/info/alternates" ]'
check "git log --all shows nothing beyond BASE" '[ "$(git -C "$work" log --all --topo-order --format=%H | head -1)" = "$BASE" ] && [ -z "$(git -C "$work" rev-list --all "^$BASE")" ]'
check "git cat-file -t FIX fails" '! git -C "$work" cat-file -t "$FIX" >/dev/null 2>&1'

if real_grade "$dir" "$tmp/before.txt"; then rc=0; else rc=$?; fi
check "hidden tests fail at BASE (exit $rc)" '[ "$rc" -ne 0 ]'
echo "    $tests_passed passed, $tests_failed failed"

git -C "$REPO" diff "$BASE" "$FIX" -- . ':!tests' | git -C "$work" apply
if real_grade "$dir" "$tmp/after.txt"; then rc=0; else rc=$?; tail -20 "$tmp/after.txt"; fi
check "hidden tests pass with the fix (exit $rc)" '[ "$rc" -eq 0 ]'
echo "    $tests_passed passed, $tests_failed failed"

$ok
