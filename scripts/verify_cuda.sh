#!/usr/bin/env bash
# Run inside an allocated CUDA development environment.
set -euo pipefail

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_dir"
for tool in nvcc nvidia-smi cuda-gdb compute-sanitizer python3 timeout; do
    command -v "$tool" >/dev/null || { echo "Missing required tool: $tool" >&2; exit 1; }
done

mkdir -p results build
result_dir=$(mktemp -d "$repo_dir/results/cuda-verify.XXXXXX")
build_dir=$(mktemp -d "$repo_dir/build/cuda-verify.XXXXXX")
echo "Results: $result_dir"
echo "Binaries: $build_dir"
python3 scripts/capture_env.py --output "$result_dir/env.json"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

source_file=labs/01-vector-add/vector_add.cu
arch=${CUDA_ARCH:-sm_80}
printf 'nvcc -O3 -lineinfo -std=c++17 -arch=%s %s\n' "$arch" "$source_file" > "$result_dir/build-flags.txt"
printf 'nvcc -O0 -g -G -std=c++17 -arch=%s %s\n' "$arch" "$source_file" >> "$result_dir/build-flags.txt"
nvcc -O3 -lineinfo -std=c++17 -arch="$arch" "$source_file" -o "$build_dir/vector_add"
nvcc -O0 -g -G -std=c++17 -arch="$arch" "$source_file" -o "$build_dir/vector_add_debug"
echo 'PASS: release and debug compilation'

for n in 1 31 32 33 255 256 257 4097 1048576; do
    timeout 30 "$build_dir/vector_add" "$n" 2 5 "$result_dir/env.json" > "$result_dir/n${n}.json"
    python3 scripts/results.py validate "$result_dir/n${n}.json"
done
echo 'PASS: GPU results match CPU reference for 9 sizes'

for checker in memcheck initcheck; do
    timeout 60 compute-sanitizer --tool "$checker" --error-exitcode 86 \
        "$build_dir/vector_add_debug" 4097 2 5 cuda-debug \
        > "$result_dir/${checker}.log" 2>&1
    if ! grep -q 'ERROR SUMMARY: 0 errors' "$result_dir/${checker}.log"; then
        echo "Missing clean $checker summary; inspect $result_dir/${checker}.log" >&2
        exit 1
    fi
    echo "PASS: Compute Sanitizer $checker"
done

# Prove a device breakpoint is reached and a kernel parameter is readable.
# cuda-gdb can return zero even when commands fail, so also inspect its output.
timeout 90 cuda-gdb --batch \
    -ex 'set pagination off' \
    -ex 'set confirm off' \
    -ex 'break vector_add' \
    -ex 'run 17 2 5 cuda-debug' \
    -ex 'info cuda threads' \
    -ex 'print n' \
    -ex 'disable breakpoints' \
    -ex 'continue' \
    --args "$build_dir/vector_add_debug" \
    > "$result_dir/cuda-gdb.log" 2>&1
python3 - "$result_dir/cuda-gdb.log" <<'PY'
import re
import sys
from pathlib import Path

log = Path(sys.argv[1]).read_text()
checks = {
    "device breakpoint": re.search(r"hit Breakpoint[^\n]*vector_add", log),
    "CUDA thread context": "CUDA thread" in log or "BlockIdx" in log,
    "read kernel parameter n=17": re.search(r"\$\d+ = 17\b", log),
    "normal exit": "exited normally" in log,
}
for name, passed in checks.items():
    print(f"{'PASS' if passed else 'FAIL'}: {name}")
if not all(checks.values()):
    print(f"Inspect {sys.argv[1]}", file=sys.stderr)
    raise SystemExit(1)
PY

printf 'PASS: CUDA compile, execution, memory checks and device debugging\n' | tee "$result_dir/SUMMARY.txt"
echo "Results: $result_dir"
