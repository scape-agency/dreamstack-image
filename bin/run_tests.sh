#!/usr/bin/env bash

# =============================================================================
# Script: run_tests.sh
# =============================================================================
# Run the test suite with coverage. pytest.ini already enables coverage for
# dreamstack.raster and writes reports to tst/reports/.
# =============================================================================

# Function to display a message and exit on error
function exit_on_error {
    echo "Error: $1"
    exit 1
}

cd "$(dirname "$0")/.." || exit_on_error "Cannot find the repository root."

# Use the project's virtual environment if there is one (Poetry's in-project .venv).
if [ -d ".venv" ]; then
    echo "Activating virtual environment..."
    source .venv/bin/activate || exit_on_error "Failed to activate virtual environment."
fi

echo "Running tests with coverage..."
PYTHONPATH=src${PYTHONPATH:+:$PYTHONPATH} python -m pytest "$@" || exit_on_error "Tests failed."

echo "All tests passed successfully."
