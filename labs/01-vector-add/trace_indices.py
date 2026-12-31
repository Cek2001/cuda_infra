#!/usr/bin/env python3
"""Walk through grid-stride indices on CPU; this is not CUDA execution or a benchmark."""
from __future__ import annotations

import argparse
from collections import Counter


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=positive_int, default=10, help="number of elements")
    parser.add_argument("--blocks", type=positive_int, default=2, help="gridDim.x")
    parser.add_argument("--threads", type=positive_int, default=4, help="blockDim.x")
    args = parser.parse_args()
    stride = args.blocks * args.threads
    if args.n > 4096 or stride > 256:
        parser.error("use n <= 4096 and blocks * threads <= 256 for this small walkthrough")

    print("CPU index walkthrough: no GPU work, no timing, no actual scheduling simulation.")
    print(f"N={args.n}, gridDim.x={args.blocks}, blockDim.x={args.threads}, stride={stride}")
    visits: Counter[int] = Counter()
    for block in range(args.blocks):
        for thread in range(args.threads):
            first = block * args.threads + thread
            indices = list(range(first, args.n, stride))
            visits.update(indices)
            print(f"block={block}, thread={thread}, first={first}: {indices or 'idle'}")

    missing = sorted(set(range(args.n)) - visits.keys())
    duplicated = sorted(index for index, count in visits.items() if count > 1)
    out_of_bounds = sorted(index for index in visits if not 0 <= index < args.n)
    print(f"missing={missing}, duplicated={duplicated}, out_of_bounds={out_of_bounds}")
    if missing or duplicated or out_of_bounds:
        return 1
    print("PASS: every element is assigned exactly once by this index formula.")
    print("This does not validate CUDA compilation, numerical results, or GPU performance.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
