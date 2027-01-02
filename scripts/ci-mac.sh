#!/usr/bin/env bash
set -euo pipefail

if [[ -d /opt/homebrew/bin ]]; then
  export PATH="/opt/homebrew/bin:$PATH"
fi

suite=${1:-}
case "$suite" in
  prod-tsan) sanitizer=tsan ;;
  app-engine-tsan) sanitizer=engine-sim-tsan ;;
  py312-asan) version=3.12; sanitizer=asan-main ;;
  py314-engine-asan) version=3.14; sanitizer=engine-sim-asan ;;
  py313-cache-tsan) version=3.13; sanitizer=cache-property-tsan ;;
  *) printf 'Unknown macOS suite: %s\n' "$suite" >&2; exit 2 ;;
esac

trap 'exit 130' INT
trap 'exit 143' TERM

metal_available() {
  xcrun --find metal >/dev/null 2>&1 && xcrun -sdk macosx metal --version >/dev/null 2>&1
}

ensure_metal() {
  local attempt delay
  for attempt in 1 2 3 4 5; do
    metal_available && return 0
    if xcodebuild -downloadComponent MetalToolchain; then
      # The downloaded toolchain can take a few seconds to mount.
      for delay in 1 2 4 8; do
        metal_available && return 0
        sleep "$delay"
      done
      metal_available && return 0
    fi
    if [[ "$attempt" != 5 ]]; then
      printf 'Metal toolchain unavailable after attempt %s; retrying.\n' "$attempt" >&2
      sleep "$((attempt * 20))"
    fi
  done
  echo 'Could not install the Metal toolchain after 5 attempts.' >&2
  return 1
}

brew_install() {
  HOMEBREW_NO_AUTO_UPDATE=1 brew install "$@"
}

ensure_python() {
  local version=$1 python="/opt/homebrew/opt/python@$1/bin/python$1"
  if [[ ! -x "$python" ]]; then
    brew_install "python@$version" >&2 || return
  fi
  if [[ ! -x "$python" ]]; then
    printf 'Python %s is not executable at %s\n' "$version" "$python" >&2
    return 1
  fi
  printf '%s\n' "$python"
}

run_with_timeout() {
  local seconds=$1 runner status=0
  shift
  if runner=$(command -v gtimeout || command -v timeout); then
    "$runner" -k 5s "$seconds" "$@" || status=$?
  else
    # Xcode supplies Python even when the image has no GNU coreutils.
    python3 -c '
from contextlib import suppress
import os
import signal
import subprocess
import sys

def cancel(signum, _frame):
    raise SystemExit(128 + signum)

for sig in (signal.SIGINT, signal.SIGTERM):
    signal.signal(sig, cancel)

child = subprocess.Popen(sys.argv[2:], start_new_session=True)
try:
    status = child.wait(timeout=int(sys.argv[1]))
except subprocess.TimeoutExpired:
    raise SystemExit(124)
finally:
    if child.returncode is None:
        with suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGKILL)
        child.wait()

raise SystemExit(status if status >= 0 else 128 - status)
' "$seconds" "$@" || status=$?
  fi
  if [[ "$status" == 124 ]]; then
    printf 'Timed out after %s seconds: %s\n' "$seconds" "$*" >&2
  fi
  return "$status"
}

run_checks() {
  ensure_metal || return
  local python
  case "$suite" in
    prod-tsan)
      python=$(ensure_python 3.13) || return
      run_with_timeout 1800 make -j"$(sysctl -n hw.ncpu)" check-source check-native-build PYTHON_CANDIDATES="$python" &&
        run_with_timeout 1800 make check-native-cpu PYTHON_CANDIDATES="$python"
      ;;
    app-engine-tsan)
      # SwiftTerm compiles Metal shaders; this does not share the engine build.
      run_with_timeout 1200 make check-app
      ;;
    *)
      python=$(ensure_python "$version") || return
      if ! command -v fish >/dev/null 2>&1; then
        brew_install fish || return
      fi
      # Test modules run four at a time, a process each (dev/tools/python_tests.py).
      run_with_timeout 1800 bash -euc '
        make -j"$(sysctl -n hw.ncpu)" check-python PYTHON_TEST_JOBS=4 PYTHON_CANDIDATES="$1"
        actual=$(.venv/bin/python -c "import sys; print(f\"{sys.version_info.major}.{sys.version_info.minor}\")")
        if [[ "$actual" != "$2" ]]; then
          printf "Expected Python %s, got %s\n" "$2" "$actual" >&2
          exit 1
        fi
      ' -- "$python" "$version"
      ;;
  esac
}

# Like the original CI step, the sanitizer runs even when setup or the
# preceding checks fail. Preserve failure from either part.
status=0
run_checks || status=$?
make -j"$(sysctl -n hw.ncpu)" "test-sanitizers-$sanitizer" || status=$?
exit "$status"
