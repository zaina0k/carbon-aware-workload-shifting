#!/usr/bin/env bash
set -euo pipefail

# ---------------------------------------------------------------------------
# test.sh — assessor entry point for running the test suite
#
# Usage: bash scripts/test.sh [--fast | --full | --integration | --coverage | --help]
#
# Run from the mza16/ root directory.
# ---------------------------------------------------------------------------

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
    cat <<EOF
Usage: bash scripts/test.sh [OPTION]

Options:
  --fast         Run fast unit tests only (excludes @pytest.mark.slow).
                 Typical runtime: ~14s.
  --full         Run the complete test suite (676 tests).
                 Typical runtime: ~75s.
  --integration  Run integration and slow tests only (@pytest.mark.integration).
  --coverage     Run the full suite with coverage report (htmlcov/).
  --help         Show this help message and exit.

If no option is given, --fast is used by default.

Requirements:
  Python >= 3.11 must be on PATH as 'python'.
  pytest must be installed (pip install -r requirements.txt).
EOF
}

check_python() {
    if ! command -v python &>/dev/null; then
        echo "ERROR: 'python' not found on PATH. Install Python >= 3.11." >&2
        exit 1
    fi
    local version
    version=$(python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
    local major minor
    major=$(echo "$version" | cut -d. -f1)
    minor=$(echo "$version" | cut -d. -f2)
    if [[ "$major" -lt 3 ]] || { [[ "$major" -eq 3 ]] && [[ "$minor" -lt 11 ]]; }; then
        echo "ERROR: Python >= 3.11 required; found Python ${version}." >&2
        exit 1
    fi
}

check_pytest() {
    if ! command -v pytest &>/dev/null && ! python -m pytest --version &>/dev/null 2>&1; then
        echo "ERROR: pytest not found. Run 'bash scripts/setup.sh' first, then activate the" >&2
        echo "       virtual environment with 'source .venv/bin/activate'." >&2
        exit 1
    fi
}

run_pytest() {
    cd "${REPO_ROOT}"
    python -m pytest "$@"
}

MODE="${1:---fast}"

case "$MODE" in
    --help|-h)
        usage
        exit 0
        ;;
    --fast)
        check_python
        check_pytest
        echo "Running fast test subset (excluding @pytest.mark.slow)..."
        run_pytest -q -m "not slow"
        ;;
    --full)
        check_python
        check_pytest
        echo "Running full test suite..."
        run_pytest -q
        ;;
    --integration)
        check_python
        check_pytest
        echo "Running integration tests only (@pytest.mark.integration)..."
        run_pytest -q -m "integration"
        ;;
    --coverage)
        check_python
        check_pytest
        echo "Running full suite with coverage..."
        run_pytest -q --cov=src --cov-report=html --cov-report=term-missing
        ;;
    *)
        echo "ERROR: Unknown option '${MODE}'." >&2
        echo "" >&2
        usage >&2
        exit 1
        ;;
esac
