"""Verify that two independent runs produced the same predictions and scores."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path


def read_json(directory, name):
    return json.loads((directory / name).read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    first, second = arguments.first, arguments.second
    config_a, config_b = (read_json(path, "config.json") for path in (first, second))
    for config in (config_a, config_b):
        config.pop("start_time")
    if config_a != config_b:
        raise ValueError("Experiment configurations differ")
    files = ["metrics.csv", "predictions.csv", "data_stats.json", "errors.csv", "analysis.json"]
    checksums = {name: [sha256(path / name) for path in (first, second)] for name in files}
    failures = [name for name, (a, b) in checksums.items() if a != b]
    if failures:
        raise ValueError(f"Reproduction mismatch: {', '.join(failures)}")
    with (first / "predictions.csv").open(newline="") as handle:
        predictions = sum(1 for _ in csv.DictReader(handle))
    report = {
        "configs_match_except_start_time": True,
        "byte_identical_files": {name: pair[0] for name, pair in checksums.items()},
        "prediction_rows": predictions,
        "run_seconds": [read_json(path, "runtime.json")["total_seconds"] for path in (first, second)],
        "peak_rss_mib": [read_json(path, "runtime.json")["peak_rss_mib"] for path in (first, second)],
    }
    arguments.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Reproduction passed: {predictions:,} prediction rows and {len(files)} output files match.")


if __name__ == "__main__":
    main()
