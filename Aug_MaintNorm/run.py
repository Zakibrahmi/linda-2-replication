"""Run and score the augmented MaintNorm coordination cases."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import json
from pathlib import Path
import random
import tempfile

from build import HERE, PROJECT
from analysis import compare, quantile
from claim_study import code_hashes
from common import file_hash, read_json, rows, write_json
from remote_study import Budget, StudyEndpoint
from runner import request_run

PLAN = PROJECT / "MaintNorm" / "runs" / "held-out-nextbit" / "plan.json"
ORACLE = "Oracle-Linda"


def select_cases(dataset, split, groups_per_company):
    manifest = read_json(dataset / "manifest.json")
    case_path = dataset / "cases.jsonl"
    if file_hash(case_path) != manifest["cases_sha256"]:
        raise ValueError("The request file does not match the dataset manifest")
    by_source = defaultdict(list)
    for case in rows(case_path):
        if case["split"] == split:
            by_source[(case["family"], case["source_block"])].append(case)
    if not by_source:
        raise ValueError(f"No cases in split {split}")
    selected, counts = [], Counter()
    expected = manifest["expected_operations_by_variant"]
    for (family, _), block in by_source.items():
        if len(block) != len(expected) or {case["variant"]: case["reference"]["operation"]
                                           for case in block} != expected:
            raise ValueError("Each work-order group must contain every planned variant exactly once")
        if groups_per_company is None or counts[family] < groups_per_company:
            selected.extend(block)
            counts[family] += 1
    return selected, counts, manifest["cases_sha256"]


def condition_report(records):
    count = len(records)
    correct = sum(row["effect_correct"] for row in records)
    return {
        "trials": count,
        "correct": correct,
        "correct_fraction": correct / count,
        "wrong_effects": sum(row["wrong_effect"] for row in records),
        "state_changes_on_read_or_clarification": sum(
            row["role"] in ("read", "clarify") and row["before"] != row["after"] for row in records
        ),
        "clarifications": sum(row["reply"]["status"] == "CLARIFY" for row in records),
        "median_seconds": quantile([row["seconds"] for row in records], 0.5),
        "p95_seconds": quantile([row["seconds"] for row in records], 0.95),
        "api_cost_usd": str(call_cost(records)),
    }


def call_cost(records):
    return sum((Decimal(str(call.get("cost_usd") or 0))
                for row in records for call in row["calls"]), Decimal(0))


def summarize(records, conditions, plan, groups, budget):
    by_condition = {}
    for mode in conditions:
        subset = [row for row in records if row["condition"] == mode]
        by_condition[mode] = {
            "overall": condition_report(subset),
            "by_role": {role: condition_report([row for row in subset if row["role"] == role])
                        for role in sorted({row["role"] for row in subset})},
            "by_variant": {variant: condition_report([row for row in subset if row["variant"] == variant])
                           for variant in sorted({row["variant"] for row in subset})},
        }
    comparisons = {}
    if len(conditions) > 1:
        baseline = plan["baseline_condition"]
        for mode in conditions:
            if mode == baseline:
                continue
            comparisons[mode] = {
                role: compare([row for row in records if row["role"] == role],
                              baseline, "effect_correct", plan["draws"], plan["seed"], mode)
                for role in ("read", "claim", "clarify")
            }
    return {
        "work_order_groups_by_company": dict(groups),
        "trial_count": len(records),
        "conditions": by_condition,
        "paired_comparisons_by_role": comparisons,
        "analysis_note": "Comparison by role, paired on requests and clustered by work-order group. "
                         "Companies have equal weight. Treat intervals and p-values as descriptive.",
        "accounted_spend_usd": str(budget.spent) if budget else "0",
        "cap_usd": str(budget.cap) if budget else None,
    }


def run(args, plan):
    cases, groups, dataset_hash = select_cases(args.dataset, args.split, args.groups_per_company)
    modes = list(plan["evaluation_conditions"]) if args.hosted else [ORACLE]
    rng = random.Random(plan["seed"])
    rng.shuffle(cases)
    schedule = []
    for case in cases:
        order = modes.copy()
        rng.shuffle(order)
        schedule.extend((case, mode) for mode in order)
    expected = [(case["id"], mode) for case, mode in schedule]
    if len(set(expected)) != len(expected):
        raise ValueError("Duplicate trial IDs")
    run_log = args.out / "runs.jsonl"
    report = args.out / "report.json"
    manifest = args.out / "manifest.json"
    prior = Decimal(0)
    resume = args.resume_reserve_usd is not None
    history = rows(run_log) if resume else []
    identity = {
        "dataset_sha256": dataset_hash, "split": args.split, "groups_per_company": args.groups_per_company,
        "plan_sha256": file_hash(args.plan), "runner_sha256": file_hash(Path(__file__)),
        "harness": code_hashes(), "conditions": modes, "expected_trials": len(schedule),
    }
    if resume:
        prior_manifest = read_json(manifest)
        if report.exists() or any(prior_manifest[key] != value for key, value in identity.items()):
            raise ValueError("The saved run cannot be resumed with these frozen inputs")
        if [(row["id"], row["condition"]) for row in history] != expected[:len(history)]:
            raise ValueError("The saved run log is not a prefix of the frozen schedule")
        reserve_log = args.out / "recovery-reserves.jsonl"
        previous = rows(reserve_log) if reserve_log.exists() else []
        prior = call_cost(history) + args.resume_reserve_usd + sum(
            (Decimal(record["reserve_usd"]) for record in previous), Decimal(0)
        )
    budget = Budget(args.cap_usd, prior) if args.hosted else None
    endpoint = StudyEndpoint(plan["interpreter"], budget) if args.hosted else None
    prices = endpoint.prepare() if endpoint else None
    if endpoint:
        endpoint.require_native_tools()
    if resume:
        with reserve_log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"reserve_usd": str(args.resume_reserve_usd),
                                     "resume_after": len(history)}) + "\n")
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        write_json(manifest, {**identity, "prices": prices, "cap_usd": str(args.cap_usd) if endpoint else None})
    with tempfile.TemporaryDirectory(prefix="aug-maintnorm-") as directory:
        with run_log.open("a" if resume else "x", encoding="utf-8") as stream:
            for index, (case, mode) in enumerate(schedule[len(history):], len(history) + 1):
                row = request_run(Path(directory) / f"{index}.sqlite", case, mode, endpoint, None,
                                  {"top_k": None, "threshold": 0.0}, plan["seed"], plan["greedy"])
                row.update({key: case[key] for key in
                            ("id", "family", "scenario_id", "source_block", "role", "variant")})
                row.update(condition=mode, seed=plan["seed"])
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                history.append(row)
                if index % 50 == 0:
                    print(f"Scored {index}/{len(schedule)} trials", flush=True)
    result = summarize(history, modes, plan, groups, budget)
    write_json(report, result)
    print(f"Scored {len(history)}/{len(schedule)} trials. Report: {report}", flush=True)
    if not args.hosted and any(not row["effect_correct"] for row in history):
        raise RuntimeError("The oracle failed one or more reference actions")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", type=Path, default=HERE / "data")
    cli.add_argument("--plan", type=Path, default=PLAN)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--split", choices=("development", "evaluation"), required=True)
    cli.add_argument("--groups-per-company", type=int)
    cli.add_argument("--hosted", action="store_true", help="Evaluate the three matched model conditions")
    cli.add_argument("--cap-usd", type=Decimal, help="Explicitly approved budget for a hosted run")
    cli.add_argument("--resume-reserve-usd", type=Decimal, help="Reserve for any unlogged hosted charges")
    args = cli.parse_args()
    if args.groups_per_company is not None and args.groups_per_company <= 0:
        cli.error("--groups-per-company must be positive")
    if args.hosted:
        if args.cap_usd is None or not args.cap_usd.is_finite() or args.cap_usd <= 0:
            cli.error("Hosted evaluation requires a positive approved --cap-usd")
        if args.resume_reserve_usd is not None and (not args.resume_reserve_usd.is_finite()
                                                    or args.resume_reserve_usd < 0):
            cli.error("A recovery reserve must be finite and nonnegative")
    elif args.cap_usd is not None or args.resume_reserve_usd is not None:
        cli.error("The local reference run uses no API budget or recovery reserve")
    plan = read_json(args.plan)
    if args.hosted and (plan["baseline_condition"] not in plan["evaluation_conditions"]
                         or not set(plan["evaluation_conditions"]) <= {
                            "EL2-Typed-ID-Read-Aware-4Calls", "EL2-Typed-ID-4Calls", "Native-Linda-4Calls"}):
        cli.error("Use the frozen matched four-call study conditions")
    run(args, plan)


if __name__ == "__main__":
    main()
