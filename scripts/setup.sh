#!/usr/bin/env bash
set -euo pipefail

# ---------------------------------------------------------------------------
# setup.sh — create a virtual environment and install project dependencies
#
# Usage: bash scripts/setup.sh [--force] [--help]
#
# Run from the mza16/ root directory.
# ---------------------------------------------------------------------------

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${REPO_ROOT}/.venv"

usage() {
    cat <<EOF
Usage: bash scripts/setup.sh [OPTION]

Creates a Python virtual environment at .venv/ and installs all
dependencies from requirements.txt.

Options:
  --force   Overwrite an existing .venv/ directory.
  --help    Show this help message and exit.

After setup, activate the environment and run the tests:
  source .venv/bin/activate
  bash scripts/test.sh --fast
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
    echo "Python ${version} found."
}

FORCE=0
for arg in "$@"; do
    case "$arg" in
        --force) FORCE=1 ;;
        --help|-h) usage; exit 0 ;;
        *)
            echo "ERROR: Unknown option '${arg}'." >&2
            echo "" >&2
            usage >&2
            exit 1
            ;;
    esac
done

check_python

if [[ -d "${VENV_DIR}" ]]; then
    if [[ "$FORCE" -eq 0 ]]; then
        echo "Virtual environment already exists at .venv/"
        echo "Re-running pip install to ensure dependencies are up to date..."
        "${VENV_DIR}/bin/pip" install --quiet -r "${REPO_ROOT}/requirements.txt"
        echo ""
        echo "Setup complete. To run the tests:"
        echo "  source .venv/bin/activate"
        echo "  bash scripts/test.sh --fast"
        exit 0
    else
        echo "Removing existing .venv/ (--force specified)..."
        rm -rf "${VENV_DIR}"
    fi
fi

echo "Creating virtual environment at .venv/ ..."
python -m venv "${VENV_DIR}"

echo "Installing dependencies from requirements.txt ..."
"${VENV_DIR}/bin/pip" install --quiet --upgrade pip
"${VENV_DIR}/bin/pip" install --quiet -r "${REPO_ROOT}/requirements.txt"

echo ""
echo "Setup complete. To run the tests:"
echo "  source .venv/bin/activate"
echo "  bash scripts/test.sh --fast"
