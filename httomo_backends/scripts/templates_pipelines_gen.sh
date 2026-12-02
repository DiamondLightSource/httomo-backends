#!/usr/bin/env bash
# Historical filename: generates backend templates; use yaml_pipelines_generator
# separately to build pipelines from directives.
set -euo pipefail

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    echo "Usage: $0 [OUTPUT_DIRECTORY [BACKEND ...]]"
    echo "Backends: tomopy httomolib httomolibgpu (default: all three)."
    echo "Uses the active Python environment; override with PYTHON=/path/to/python."
    exit 0
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
OUTPUT_DIR="${1:-$PACKAGE_DIR/yaml_templates}"
if (( $# )); then
    shift
fi
if (( $# == 0 )); then
    set -- tomopy httomolib httomolibgpu
fi
# Validate all choices before generating any files.
for backend in "$@"; do
    case "$backend" in
        tomopy|httomolib|httomolibgpu) ;;
        *) echo "Unknown backend: $backend" >&2; exit 2 ;;
    esac
done

for backend in "$@"; do
    "${PYTHON:-python}" "$SCRIPT_DIR/yaml_templates_generator.py" --supported-only \
        -i "$PACKAGE_DIR/methods_database/packages/backends/$backend/${backend}_modules.yaml" \
        -o "$OUTPUT_DIR/$backend"
done
