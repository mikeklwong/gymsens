#!/usr/bin/env python3
"""Evaluate video-time predictions against manually labeled ground truth.

Predictions CSV from --history-csv: time_s, station_id, predicted_state, reason
Truth CSV: station_id, start_s, end_s, state (free/occupied/unknown)

Sampling is approximately once per second per station. These are sampled
rather than duration-weighted metrics; report unknown coverage separately.
"""
import argparse
import csv
import json
from collections import defaultdict

STATES = {"free", "occupied", "unknown"}


def evaluate(prediction_rows, truth_rows):
    intervals = defaultdict(list)
    for row in truth_rows:
        station = row["station_id"]
        start, end, state = float(row["start_s"]), float(row["end_s"]), row["state"].lower()
        if state not in STATES or end <= start:
            raise ValueError(f"Invalid truth interval for station {station}: {row}")
        intervals[station].append((start, end, state))
    for st, entries in intervals.items():
        entries.sort()
        if any(entries[i][1] > entries[i+1][0] for i in range(len(entries)-1)):
            raise ValueError(f"Overlapping truth intervals for {st}")
    counts = defaultdict(lambda: defaultdict(int))
    for row in prediction_rows:
        st = row["station_id"]
        if st not in intervals:
            continue
        t, pred = float(row["time_s"]), row["predicted_state"].lower()
        if pred not in STATES:
            raise ValueError(f"Invalid prediction state: {pred}")
        true = next((s for start, end, s in intervals[st] if start <= t < end), None)
        if true in (None, "unknown"):
            continue
        counts[st][(true, pred)] += 1
    output = {}
    for st, pair_counts in counts.items():
        total = sum(pair_counts.values())
        tf = pair_counts[("free", "free")]
        fo = pair_counts[("occupied", "free")]  # dangerous false-free
        to = pair_counts[("occupied", "occupied")]
        occ_truth = sum(v for (truth, _), v in pair_counts.items() if truth == "occupied")
        unknown = sum(v for (_, pred), v in pair_counts.items() if pred == "unknown")
        def ratio(a, b):
            return round(a / b, 4) if b else None
        output[st] = {
            "labeled_samples": total,
            "unknown_fraction": ratio(unknown, total),
            "free_precision": ratio(tf, tf+fo),
            "false_free_rate_among_occupied": ratio(fo, occ_truth),
            "occupied_recall_including_unknown": ratio(to, occ_truth),
        }
    return output


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--max-false-free-rate", type=float, default=None,
                    help="Fail when false-free rate among truly occupied samples exceeds this limit (0..1)")
    ap.add_argument("--min-free-precision", type=float, default=None,
                    help="Fail when free precision is below this limit (0..1)")
    ap.add_argument("--max-unknown-fraction", type=float, default=None,
                    help="Fail when unknown predictions exceed this fraction (0..1)")
    ap.add_argument("--min-samples", type=int, default=1,
                    help="Minimum labeled prediction samples required PER station (default: 1)")
    args = ap.parse_args()
    for name in ("max_false_free_rate", "min_free_precision", "max_unknown_fraction"):
        value = getattr(args, name)
        if value is not None and not 0 <= value <= 1:
            ap.error(f"--{name.replace('_', '-')} must be between 0 and 1")
    if args.min_samples < 1:
        ap.error("--min-samples must be >= 1")
    with open(args.predictions, newline="", encoding="utf-8") as f:
        preds = list(csv.DictReader(f))
    with open(args.truth, newline="", encoding="utf-8") as f:
        truth = list(csv.DictReader(f))
    report = evaluate(preds, truth)
    failures = []
    required_stations = {r["station_id"] for r in truth if r["state"].lower() in {"free", "occupied"}}
    if not required_stations:
        failures.append("Ground truth has no known occupied/free intervals")
    for station in sorted(required_stations):
        metrics = report.get(station)
        if not metrics or metrics["labeled_samples"] < args.min_samples:
            failures.append(f"{station}: insufficient labeled samples (need {args.min_samples})")
            continue
        for key, limit, lower_is_better in (
            ("false_free_rate_among_occupied", args.max_false_free_rate, True),
            ("free_precision", args.min_free_precision, False),
            ("unknown_fraction", args.max_unknown_fraction, True),
        ):
            if limit is None:
                continue
            value = metrics[key]
            if value is None:
                failures.append(f"{station}: cannot calculate {key}; coverage insufficient")
            elif (value > limit if lower_is_better else value < limit):
                failures.append(f"{station}: {key}={value} violates threshold {limit}")
    print(json.dumps({"stations": report, "passed": not failures, "failures": failures}, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()