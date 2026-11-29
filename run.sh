#!/bin/sh
set -eu

cd "$(dirname "$0")"
build_dir="${BUILD_DIR:-build}"

cmake -S . -B "$build_dir"
cmake --build "$build_dir" --target vector_search_app --parallel

if [ "$#" -eq 0 ]; then
    set -- --dataset-dir "benches/datasets/${DATASET:-sift}"
fi
exec "$build_dir/algorithm" "$@"
