# shellcheck shell=bash disable=SC2034
# Shared by run_task.sh and verify_real.sh for the real-<issue>-<slug> tasks. Source it; do not run it.
#
# A real task directory holds TASK.md (the prompt), repo.env (REPO, BASE, FIX, ISSUE, CLOSED_AT), hidden/ (the test
# files from the fix commit, at their repository paths) and tests.txt (the pytest selectors that grade the run).

# real_setup <task-dir> <tmp>
# Builds $tmp/repo, a git repository that holds only BASE and its history, and $tmp/venv, a Python that imports
# agent_trace from $tmp/repo/src and pytest from the shared venv. Sets REPO, BASE, FIX, ISSUE, work and run_venv.
# The repository is made with git init and a fetch of BASE alone: no remote, no refs, no FETCH_HEAD and no
# alternates, so the fix commit is neither reachable nor present as an object.
real_setup() {
  local dir=$1 tmp=$2 shared_site site
  REPO="" BASE="" FIX="" ISSUE=""
  # shellcheck disable=SC1091
  . "$dir/repo.env"
  REPO=${AGENT_TRACE_REPO:-$REPO}
  work=$tmp/repo
  git init -q "$work"
  git -C "$work" fetch -q --no-tags "$REPO" "$BASE"
  git -C "$work" -c advice.detachedHead=false checkout -q --detach "$BASE"
  rm -f "$work/.git/FETCH_HEAD"
  printf '__pycache__/\n.pytest_cache/\n.agent-traces/\n' >>"$work/.git/info/exclude"
  if git -C "$work" cat-file -e "$FIX" 2>/dev/null || [ -n "$(git -C "$work" for-each-ref)" ] \
    || [ -n "$(git -C "$work" rev-list --all "^$BASE")" ]; then
    echo "real_setup: the work tree can reach more than BASE" >&2
    return 1
  fi

  # Agent and grader both get this Python first on PATH. The global agent-strace (a uv tool) keeps its own
  # interpreter, and PYTHONPATH stays unset, so the agent-strace hooks never run the code under test.
  run_venv=$tmp/venv
  python3 -m venv --without-pip "$run_venv"
  shared_site=$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
  site=$("$run_venv/bin/python3" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
  printf '%s\n%s\n' "$work/src" "$shared_site" >"$site/agent-trace-work.pth"
  printf '#!/bin/sh\nexec "%s" -m pytest "$@"\n' "$run_venv/bin/python3" >"$run_venv/bin/pytest"
  chmod +x "$run_venv/bin/pytest"
}

# real_grade <task-dir> <pytest-output-file>
# Copies hidden/ over the work tree and runs the selectors in tests.txt from it. Returns pytest's exit code and sets
# tests_passed and tests_failed (failed plus errors) from pytest's summary line.
real_grade() {
  local dir=$1 output=$2 rc=0 summary
  cp -R "$dir/hidden/." "$work/"
  # Some agent-trace tests leave temporary directories behind; keep them inside the run's own directory.
  mkdir -p "$work/../tmp"
  # shellcheck disable=SC2046
  (cd "$work" && PATH=$run_venv/bin:$PATH TMPDIR=$(cd "$work/../tmp" && pwd) python3 -m pytest -q -p no:cacheprovider $(grep -v '^#' "$dir/tests.txt")) \
    >"$output" 2>&1 || rc=$?
  summary=$(grep -E '^(=+ )?[0-9]+ (passed|failed|error)' "$output" | tail -1)
  tests_passed=$(printf '%s' "$summary" | grep -oE '[0-9]+ passed' | grep -oE '[0-9]+' || echo 0)
  tests_failed=$(($(printf '%s' "$summary" | grep -oE '[0-9]+ failed' | grep -oE '[0-9]+' || echo 0) \
    + $(printf '%s' "$summary" | grep -oE '[0-9]+ errors?' | grep -oE '[0-9]+' || echo 0)))
  return $rc
}
