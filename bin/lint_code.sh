#!/usr/bin/env bash

# =============================================================================
# Script: lint_code.sh
# =============================================================================
# This script runs ruff (or flake8 if ruff is missing) on src/dreamstack/video.
# =============================================================================

# Function to display a message and exit on error
function exit_on_error {
    echo "Error: $1"
    exit 1
}

# Run ruff to lint the codebase (fallback to flake8)
echo "Linting the codebase..."
if command -v ruff &> /dev/null; then
    ruff check src/dreamstack/raster/ || exit_on_error "Linting failed."
elif command -v flake8 &> /dev/null; then
    flake8 src/dreamstack/raster/ || exit_on_error "Linting failed."
else
    exit_on_error "No linter found. Install ruff or flake8."
fi

echo "Codebase linted successfully."
