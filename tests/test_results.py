import copy
import importlib.util
import math
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("results", ROOT / "scripts/results.py")
results = importlib.util.module_from_spec(spec)
spec.loader.exec_module(results)


class ResultsTests(unittest.TestCase):
    def setUp(self):
        self.record = results.load_record(ROOT / "benchmarks/examples/vector_add.synthetic.json")

    def test_summary_known_values(self):
        value = results.summarize(self.record)
        self.assertEqual(value["median_ms"], 0.1)
        self.assertEqual(value["p95_ms_nearest_rank"], 0.11)
        self.assertAlmostEqual(value["effective_gbps_at_median"], 125.82912)
        self.assertEqual(value["measurement_type"], "synthetic_example")

    def test_reject_nonfinite_zero_and_bool(self):
        for bad in (math.nan, math.inf, -1, 0, True, "1"):
            with self.subTest(value=bad):
                record = copy.deepcopy(self.record)
                record["samples"] = [bad]
                with self.assertRaises(results.ValidationError):
                    results.validate_record(record)

    def test_reject_missing_and_empty_samples(self):
        record = copy.deepcopy(self.record)
        del record["measurement_type"]
        with self.assertRaises(results.ValidationError):
            results.validate_record(record)
        self.record["samples"] = []
        with self.assertRaises(results.ValidationError):
            results.validate_record(self.record)

    def test_reject_wrong_schema_and_gpu_count(self):
        for field, value in (("schema_version", True), ("schema_version", 2)):
            record = copy.deepcopy(self.record)
            record[field] = value
            with self.assertRaises(results.ValidationError):
                results.validate_record(record)
        self.record["hardware"]["gpu_count"] = True
        with self.assertRaises(results.ValidationError):
            results.validate_record(self.record)

    def test_compare_correct_matching_records(self):
        candidate = copy.deepcopy(self.record)
        candidate["variant"] = "example_candidate"
        candidate["samples"] = [value / 2 for value in candidate["samples"]]
        self.assertEqual(results.compare(self.record, candidate)["median_speedup"], 2)

    def test_compare_rejects_mismatch(self):
        for field, value in (("timing_scope", "end_to_end"), ("measurement_type", "measured"), ("workload", {"n": 2})):
            candidate = copy.deepcopy(self.record)
            candidate[field] = value
            with self.assertRaises(results.ValidationError):
                results.compare(self.record, candidate)
        candidate = copy.deepcopy(self.record)
        candidate["metadata"]["environment_id"] = "different"
        with self.assertRaises(results.ValidationError):
            results.compare(self.record, candidate)

    def test_failed_correctness_does_not_report_bandwidth(self):
        self.record["correctness"]["passed"] = False
        self.assertNotIn("effective_gbps_at_median", results.summarize(self.record))
        with self.assertRaises(results.ValidationError):
            results.compare(self.record, self.record)

    def test_extreme_numbers_are_handled(self):
        for bad in (10 ** 400, 5e-324):
            record = copy.deepcopy(self.record)
            record["samples"] = [bad]
            with self.assertRaises(results.ValidationError):
                results.validate_record(record)
        record = copy.deepcopy(self.record)
        record["samples"] = [1e308, 1e308]
        del record["bytes_per_sample"]
        del record["work_units_per_sample"]
        self.assertEqual(results.summarize(record)["median_ms"], 1e308)
        record["samples"] = [1e-300]
        record["bytes_per_sample"] = 1e308
        with self.assertRaises(results.ValidationError):
            results.summarize(record)

    def test_percentile_boundaries(self):
        self.assertEqual(results.percentile_nearest_rank([3, 1, 2], 100), 3)
        with self.assertRaises(ValueError):
            results.percentile_nearest_rank([], 95)


if __name__ == "__main__":
    unittest.main()
