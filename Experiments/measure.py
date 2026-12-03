"""Integrate external input-power readings over a recorded run interval."""
import csv
import math
from pathlib import Path
import statistics

from common import read_json


def load_meter(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        pairs = [(float(r["epoch_seconds"]), float(r["watts"])) for r in csv.DictReader(stream)]
    if len(pairs) < 2 or any(not math.isfinite(t) or not math.isfinite(w) or w < 0 for t, w in pairs):
        raise ValueError("Meter CSV needs at least two finite readings and nonnegative watts")
    if any(a[0] >= b[0] for a, b in zip(pairs, pairs[1:])):
        raise ValueError("Meter timestamps must increase strictly")
    return pairs


def integrate(pairs, start, end, max_gap):
    if not pairs[0][0] <= start < end <= pairs[-1][0]:
        raise ValueError("Meter observations must bracket the complete interval")
    joules = 0
    for (a, wa), (b, wb) in zip(pairs, pairs[1:]):
        left, right = max(a, start), min(b, end)
        if left >= right:
            continue
        if b - a > max_gap:
            raise ValueError("Meter has an unsupported sampling gap")
        power_left = wa + (wb-wa)*(left-a)/(b-a)
        power_right = wa + (wb-wa)*(right-a)/(b-a)
        joules += (power_left+power_right)*(right-left)/2
    return joules


def energy(run_dir, meter, idle_meter, idle_start, idle_end, max_gap, calibration):
    from common import file_hash, rows
    manifest = read_json(run_dir / "manifest.json")
    done = read_json(run_dir / "complete.json")
    if manifest["suite"] != "workflow" or manifest["smoke"]:
        raise ValueError("Use a measured workflow run")
    if len(manifest["conditions"]) != 1:
        raise ValueError("Measure one condition per external meter interval")
    log = run_dir / "runs.jsonl"
    if file_hash(log) != done["sha256"]:
        raise ValueError("Run log hash differs from completion record")
    start, end = manifest["workload_started_epoch"], done["workload_ended_epoch"]
    elapsed = end - start
    if idle_end - idle_start < elapsed:
        raise ValueError("Provide an idle trace at least as long as the workload")
    if max_gap <= 0:
        raise ValueError("Meter gap limit must be positive")
    gross = integrate(load_meter(meter), start, end, max_gap)
    idle_joules = integrate(load_meter(idle_meter), idle_start, idle_start + elapsed, max_gap)
    successes = sum(r["violation_free_complete"] for r in rows(log))
    return {"condition": manifest["conditions"][0], "seconds": elapsed, "gross_j": gross,
            "idle_j": idle_joules, "incremental_j": gross - idle_joules,
            "successful_workflows": successes, "gross_j_per_success": gross/successes if successes else None,
            "incremental_j_per_success": (gross-idle_joules)/successes if successes else None,
            "meter_sha256": file_hash(meter), "idle_sha256": file_hash(idle_meter),
            "calibration": calibration, "max_gap_seconds": max_gap}

