"""Audit grouped GeoMeter reports from Microsoft's Eureka-Bench-Logs.

Download the pinned archive and audit it with standard Python:

    rev=5a7a86aa90641eae7b74353bd3088fa6db19e3cc
    curl -fsSL "https://huggingface.co/datasets/microsoft/Eureka-Bench-Logs/resolve/$rev/GeoMeter.zip" -o GeoMeter.zip
    python replay_geometer.py GeoMeter.zip

Optionally replay from an installed Eureka checkout with its dependencies
and NLTK wordnet cached. Set PYTHONPATH to the checkout under test:

    PYTHONPATH=. python -P /path/to/replay_geometer.py /path/to/GeoMeter.zip --replay

Tested on CPython 3.12.16 with pandas 2.2.3 and 3.1.2.
PR #213 base a799da5dd91ad01cfd6248bb72f47bfa68e0e3cb yields 6/21 strict JSON reports.
PR #213 head d4ee4f5f85ca1580fbd54576fb7c6dbe109c889d yields 21/21 strict JSON reports.

Only category and precomputed result fields are counted. No model is run.
Identical pairs of metric logs and grouped reports are counted once.
"""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ARCHIVE = "2455f60bb7fc38318cb75f4b5f3c2b909717f45e1a0c7c557eb7c0c01909295a"
METRIC = "GeoMCQMetric_result"


def runs(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != ARCHIVE:
        raise ValueError("Unexpected GeoMeter.zip SHA-256")
    seen = set()
    reports = 0
    with ZipFile(path) as archive:
        for name in archive.namelist():
            if not name.endswith(f"_{METRIC}_grouped_by_category_report.json"):
                continue
            reports += 1
            report = archive.read(name)
            metrics = archive.read(name.rsplit("/", 1)[0] + "/metric_results.jsonl")
            key = (hashlib.sha256(metrics).digest(), report)
            if key in seen:
                continue
            seen.add(key)
            rows = []
            for line in metrics.splitlines():
                row = json.loads(line)
                rows.append((row["category"], row[METRIC]))
            yield rows, report
    print("Grouped reports", reports, "duplicate pairs", reports - len(seen))


def replay(rows):
    import pandas as pd
    from eureka_ml_insights.metrics import CountAggregator

    with TemporaryDirectory() as directory:
        agg = CountAggregator([METRIC], directory, group_by="category")
        agg.aggregate(pd.DataFrame(rows, columns=["category", METRIC]))
        agg.write_results()
        return Path(agg.output_file).read_bytes()


def compare(report, rows, stats):
    counts = defaultdict(Counter)
    for category, label in rows:
        counts[category][label] += 1
    labels = {label for _, label in rows}
    payload = json.loads(report)
    assert set(payload) == {METRIC}
    grouped = payload[METRIC]
    assert grouped.keys() == counts.keys()
    missing = set()
    for category, values in grouped.items():
        assert values.keys() == labels
        for label, value in values.items():
            expected = counts[category][label]
            if math.isnan(value):
                assert expected == 0
                missing.add((category, label))
                stats["NaN cells"] += 1
            else:
                assert value == expected
                stats["exact counts"] += 1
    stats["reports"] += 1
    stats["rows"] += len(rows)
    try:
        json.dumps(grouped, allow_nan=False)
    except ValueError:
        assert missing
        stats["invalid JSON"] += 1
    else:
        assert not missing
    return missing


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--replay", action="store_true", help="also regenerate reports using the current checkout"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use standard Python with assertions enabled")
    original, regenerated, absent = Counter(), Counter(), Counter()
    for rows, report in runs(args.archive):
        missing = compare(report, rows, original)
        absent.update(missing)
        if args.replay:
            remaining = compare(replay(rows), rows, regenerated)
            assert remaining <= missing
    print("Deduplicated archived reports", dict(original))
    print("NaN cells by (category, label)", dict(absent))
    if args.replay:
        import pandas as pd

        print("Regenerated with pandas", pd.__version__, dict(regenerated))
        print("Strict JSON reports", regenerated["reports"] - regenerated["invalid JSON"])


if __name__ == "__main__":
    main()
