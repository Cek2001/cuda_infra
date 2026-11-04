#!/usr/bin/env python3
"""Validate and summarize benchmark records without third-party dependencies.

Synthetic examples remain labelled. This tool never manufactures measurements.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


class ValidationError(ValueError):
    pass


def finite_number(value: object, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{name} must be a number")
    try:
        normalized = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValidationError(f"{name} is outside the supported numeric range") from exc
    if not math.isfinite(normalized) or (positive and normalized <= 0):
        raise ValidationError(f"{name} must be finite" + (" and > 0" if positive else ""))
    return normalized


def validate_record(record: object) -> dict:
    if not isinstance(record, dict):
        raise ValidationError("record must be an object")
    required = ("schema_version", "measurement_type", "benchmark", "variant", "hardware",
                "workload", "timing_scope", "unit", "samples", "correctness", "metadata")
    missing = [key for key in required if key not in record]
    if missing:
        raise ValidationError("missing fields: " + ", ".join(missing))
    if type(record["schema_version"]) is not int or record["schema_version"] != 1:
        raise ValidationError("schema_version must be integer 1")
    if record["measurement_type"] not in ("measured", "synthetic_example"):
        raise ValidationError("measurement_type must be measured or synthetic_example")
    for key in ("benchmark", "variant", "timing_scope"):
        if not isinstance(record[key], str) or not record[key].strip():
            raise ValidationError(f"{key} must be nonempty text")
    if record["unit"] != "ms":
        raise ValidationError("unit must be ms; convert explicitly, not silently")
    samples = record["samples"]
    if not isinstance(samples, list) or not samples:
        raise ValidationError("samples must be a nonempty list")
    for index, sample in enumerate(samples):
        value = finite_number(sample, f"samples[{index}]", positive=True)
        if value / 1000 == 0:
            raise ValidationError("sample is too small to represent in seconds")
    for key in ("hardware", "workload", "correctness", "metadata"):
        if not isinstance(record[key], dict):
            raise ValidationError(f"{key} must be an object")
    hardware = record["hardware"]
    count = hardware.get("gpu_count")
    if type(count) is not int or count < 0:
        raise ValidationError("hardware.gpu_count must be a nonnegative integer")
    if not isinstance(hardware.get("gpu_name"), str) or not hardware["gpu_name"].strip():
        raise ValidationError("hardware.gpu_name must be nonempty text")
    if type(record["correctness"].get("passed")) is not bool:
        raise ValidationError("correctness.passed must be boolean")
    if not isinstance(record["metadata"].get("environment_id"), str) or not record["metadata"]["environment_id"].strip():
        raise ValidationError("metadata.environment_id must identify the saved environment")
    for key in ("max_abs_error", "atol", "rtol"):
        if key in record["correctness"]:
            value = finite_number(record["correctness"][key], f"correctness.{key}")
            if value < 0:
                raise ValidationError(f"correctness.{key} must be >= 0")
    for key in ("bytes_per_sample", "work_units_per_sample"):
        if key in record:
            finite_number(record[key], key, positive=True)
    return record


def load_record(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as source:
        return validate_record(json.load(source))


def percentile_nearest_rank(samples: list[float], percentile: float) -> float:
    if not samples or not (0 < percentile <= 100):
        raise ValueError("nonempty samples and 0 < percentile <= 100 required")
    ordered = sorted(samples)
    return ordered[math.ceil(percentile / 100 * len(ordered)) - 1]


def safe_median(samples: list[float]) -> float:
    ordered = sorted(float(value) for value in samples)
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else ordered[middle - 1] / 2 + ordered[middle] / 2


def summarize(record: dict) -> dict:
    validate_record(record)
    samples = record["samples"]
    median = safe_median(samples)
    result = {
        "measurement_type": record["measurement_type"],
        "benchmark": record["benchmark"], "variant": record["variant"],
        "correctness_passed": record["correctness"]["passed"],
        "sample_count": len(samples), "timing_scope": record["timing_scope"],
        "median_ms": median, "p95_ms_nearest_rank": percentile_nearest_rank(samples, 95),
        "min_ms": min(samples), "max_ms": max(samples),
    }
    if record["correctness"]["passed"]:
        if "bytes_per_sample" in record:
            result["effective_gbps_at_median"] = finite_number(
                (float(record["bytes_per_sample"]) / median) / 1e6, "derived effective bandwidth", positive=True)
        if "work_units_per_sample" in record:
            result["work_units_per_second_at_median"] = finite_number(
                float(record["work_units_per_sample"]) / (median / 1000), "derived throughput", positive=True)
    else:
        result["warning"] = "Correctness failed: do not report speedup or performance success."
    if len(samples) < 20:
        result["sampling_note"] = "Fewer than 20 samples: tail estimates are coarse."
    return result


def compare(baseline: dict, candidate: dict) -> dict:
    validate_record(baseline)
    validate_record(candidate)
    for key in ("measurement_type", "benchmark", "hardware", "workload", "timing_scope", "unit"):
        if baseline[key] != candidate[key]:
            raise ValidationError(f"cannot compare: {key} differs")
    if baseline["metadata"]["environment_id"] != candidate["metadata"]["environment_id"]:
        raise ValidationError("cannot compare: environment_id differs")
    for record in (baseline, candidate):
        if not record["correctness"]["passed"]:
            raise ValidationError("cannot compare: correctness failed")
    return {
        "measurement_type": baseline["measurement_type"],
        "baseline": baseline["variant"], "candidate": candidate["variant"],
        "median_speedup": finite_number(safe_median(baseline["samples"]) / safe_median(candidate["samples"]), "derived speedup", positive=True),
        "note": "Check the experiment protocol manually; matching fields cannot prove fairness.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "summarize"):
        sub.add_parser(name).add_argument("path")
    comparison = sub.add_parser("compare")
    comparison.add_argument("baseline")
    comparison.add_argument("candidate")
    args = parser.parse_args(argv)
    try:
        if args.command == "compare":
            output = compare(load_record(args.baseline), load_record(args.candidate))
        else:
            record = load_record(args.path)
            output = {"valid": True, "measurement_type": record["measurement_type"]} if args.command == "validate" else summarize(record)
        print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
