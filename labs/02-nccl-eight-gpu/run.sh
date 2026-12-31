#!/usr/bin/env bash
set -euo pipefail
repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$repo_dir"
mkdir -p results
result_dir=$(mktemp -d "$repo_dir/results/nccl-eight.XXXXXX")
echo "Results: $result_dir"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv > "$result_dir/gpus.csv"
nvidia-smi topo -m > "$result_dir/topology.txt"
python3 scripts/capture_env.py --output "$result_dir/env.json"
sha256sum labs/02-nccl-eight-gpu/demo.py labs/02-nccl-eight-gpu/run.sh > "$result_dir/source-sha256.txt"
cp labs/02-nccl-eight-gpu/demo.py "$result_dir/demo.py"
export OMP_NUM_THREADS=1
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,GRAPH
export NCCL_DEBUG_FILE="$result_dir/nccl.%h.%p.log"
# Respect the scheduler's CUDA_VISIBLE_DEVICES; each process binds LOCAL_RANK.
timeout --signal=TERM --kill-after=15s 300s \
    torchrun --standalone --nnodes=1 --nproc_per_node=8 \
    labs/02-nccl-eight-gpu/demo.py --output "$result_dir/result.json" \
    2>&1 | tee "$result_dir/run.log"
python3 - "$result_dir/result.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as source:
    data = json.load(source)
assert data["passed"] and data["backend"] == "nccl"
assert data["world_size"] == data["distinct_gpus"] == len(data["ranks"]) == 8
assert {r["rank"] for r in data["ranks"]} == set(range(8))
for row in data["ranks"]:
    assert row["all_reduce"] == [36.0] * 4
    assert row["all_gather"] == list(range(8))
    assert row["reduce_scatter"] == [800 * row["rank"] + 36.0] * 4
    assert row["broadcast"] == 123.0 and row["large_all_reduce_exact_match"]
print("PASS: saved eight-rank results verified")
PY
echo "Results: $result_dir"
