#!/usr/bin/env bash
set -euo pipefail

if (( $# > 1 )) || [[ $# == 1 && $1 != --validator ]]; then
    echo "Usage: bash examples/m3tooleval.sh [--validator]" >&2
    exit 2
fi

weave init M3ToolEval
weave build M3ToolEval
weave calibrate M3ToolEval
weave evaluate M3ToolEval "$@"
