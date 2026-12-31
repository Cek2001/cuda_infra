#!/usr/bin/env python3
"""Eight actual CUDA devices, eight processes, four NCCL collectives.

Run with torchrun --standalone --nproc_per_node=8 demo.py --output <new.json>.
This is a correctness demonstration with illustrative latency, not nccl-tests.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import statistics
import time

import torch
import torch.distributed as dist


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_world = int(os.environ["LOCAL_WORLD_SIZE"])
    if world != 8 or local_world != 8 or torch.cuda.device_count() != 8:
        raise RuntimeError("This demo requires one node, 8 ranks and exactly 8 visible GPUs")
    if not dist.is_nccl_available():
        raise RuntimeError("This PyTorch build does not provide NCCL")
    if args.output.exists():
        raise FileExistsError(f"Choose a new output path: {args.output}")

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", timeout=timedelta(seconds=90), device_id=device)
    try:
        # 1. Each rank contributes rank+1: SUM(1..8) = 36 on every GPU.
        values = torch.full((4,), float(rank + 1), device=device)
        dist.all_reduce(values, op=dist.ReduceOp.SUM)
        torch.testing.assert_close(values, torch.full_like(values, 36), rtol=0, atol=0)

        # 2. Gather each rank's ID, in rank order, on every GPU.
        own_id = torch.tensor([rank], dtype=torch.int64, device=device)
        gathered_ids = [torch.empty_like(own_id) for _ in range(world)]
        dist.all_gather(gathered_ids, own_id)
        ids = torch.cat(gathered_ids)
        torch.testing.assert_close(ids, torch.arange(world, device=device), rtol=0, atol=0)

        # 3. Sum inputs, then return chunk r to rank r: each element is 800*r+36.
        chunks = torch.arange(world, dtype=torch.float32, device=device).repeat_interleave(4)
        scatter_input = chunks * 100 + rank + 1
        scattered = torch.empty(4, device=device)
        dist.reduce_scatter_tensor(scattered, scatter_input, op=dist.ReduceOp.SUM)
        expected_scatter = 800 * rank + 36
        torch.testing.assert_close(scattered, torch.full_like(scattered, expected_scatter), rtol=0, atol=0)

        # 4. Rank 0 provides 123; all other ranks start with zero.
        broadcast_value = torch.tensor([123.0 if rank == 0 else 0.0], device=device)
        dist.broadcast(broadcast_value, src=0)
        torch.testing.assert_close(broadcast_value, torch.full_like(broadcast_value, 123), rtol=0, atol=0)

        # 5. A nonuniform 4 MiB tensor exercises larger transfers on all 8 GPUs.
        # Reset BEFORE each timed call, avoiding exponential growth from repeated sums.
        elements = 1 << 20
        pattern = torch.arange(elements, dtype=torch.float32, device=device).remainder(97)
        source = pattern + rank + 1
        buffer = torch.empty_like(source)
        expected = pattern * world + world * (world + 1) // 2
        elapsed_ms = []
        for iteration in range(13):
            buffer.copy_(source)
            dist.barrier()
            torch.cuda.synchronize()
            started = time.perf_counter()
            dist.all_reduce(buffer, op=dist.ReduceOp.SUM)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - started) * 1000
            if iteration >= 3:
                elapsed_ms.append(elapsed)
        torch.testing.assert_close(buffer, expected, rtol=0, atol=0)

        properties = torch.cuda.get_device_properties(device)
        record = {
            "rank": rank,
            "local_rank": local_rank,
            "device": torch.cuda.get_device_name(device),
            "device_uuid": str(properties.uuid),
            "input_value": rank + 1,
            "all_reduce": values.cpu().tolist(),
            "all_gather": ids.cpu().tolist(),
            "reduce_scatter": scattered.cpu().tolist(),
            "broadcast": broadcast_value.item(),
            "large_all_reduce_exact_match": True,
            "latency_ms": elapsed_ms,
        }
        records = [None] * world
        dist.all_gather_object(records, record)
        if rank == 0:
            if len({r["device_uuid"] for r in records}) != 8:
                raise RuntimeError("The ranks did not bind 8 distinct physical GPUs")
            slowest_each_round = [max(r["latency_ms"][i] for r in records) for i in range(10)]
            report = {
                "passed": True,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "backend": dist.get_backend(),
                "world_size": world,
                "distinct_gpus": 8,
                "torch": torch.__version__,
                "cuda_runtime": torch.version.cuda,
                "nccl_version": list(torch.cuda.nccl.version()),
                "large_tensor_bytes_per_rank": source.numel() * source.element_size(),
                "timing_scope": "host-observed all_reduce + CUDA synchronize; max across ranks; copies and barrier excluded",
                "warmup": 3,
                "measured_rounds": 10,
                "slowest_rank_median_ms": statistics.median(slowest_each_round),
                "ranks": records,
            }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x") as out:
                json.dump(report, out, indent=2)
                out.write("\n")
            for r in records:
                print(f"rank={r['rank']} GPU={r['local_rank']} input={r['input_value']} "
                      f"all_reduce={r['all_reduce']} all_gather={r['all_gather']} "
                      f"reduce_scatter={r['reduce_scatter']} broadcast={r['broadcast']} PASS", flush=True)
            print(f"PASS: backend=NCCL, 8 ranks / 8 distinct GPUs; report={args.output}", flush=True)
            print(f"4 MiB AllReduce illustrative median (slowest rank): "
                  f"{report['slowest_rank_median_ms']:.3f} ms", flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
