"""Evaluate the OWL-T-inspired template adapter on the frozen Augmented MaintNorm cases."""

from argparse import ArgumentParser
from decimal import Decimal
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from build import HERE
from analysis import compare
from claim_study import code_hashes
from common import file_hash, read_json, rows, write_json
from models import infer_brahmi
from remote_study import Budget, StudyEndpoint
from run import PLAN, call_cost, select_cases, summarize
from runner import exact_action, request_run
from safety_metrics import GUARDED, changed, summarize as safety_summary


BASE = HERE / "runs" / "hosted-held-out"
DATA = HERE / "data"
OUT = HERE / "runs" / "owl-t-comparison"
CONDITION = "Brahmi-OWL-T-4Calls"
TYPED_ENGINE = "EL2-Typed-ID-4Calls"
METADATA = ("id", "family", "scenario_id", "source_block", "role", "variant")
TYPED_PROPOSAL = {"operation", "payload", "constraints", "query", "wait_ms", "expected_effect"}


class OwlTEndpoint(StudyEndpoint):
    """Replace request interpretation while reusing the frozen typed execution path."""

    def ask(self, system, payload, schema, seed, *, greedy=False, remaining=None, records, tools=None):
        if schema and set(schema.get("properties", {})) == TYPED_PROPOSAL and "utterance" in payload:
            action = infer_brahmi(self, payload, seed, greedy, records, remaining,
                                  payload.get("validation_feedback"))
            return {"operation": action["operation"],
                    "payload": action.get("payload", {}), "constraints": action.get("constraints", {}),
                    "query": action.get("query", ""), "wait_ms": action.get("wait_ms", 0),
                    "expected_effect": action.get("expected_effect", "")}
        return super().ask(system, payload, schema, seed, greedy=greedy, remaining=remaining,
                           records=records, tools=tools)


def frozen_inputs():
    prior = read_json(BASE / "manifest.json")
    prior_safety = read_json(BASE / "safety-report.json")
    plan = read_json(PLAN)
    cases, groups, corpus_hash = select_cases(DATA, "evaluation", None)
    if (corpus_hash != prior["dataset_sha256"] or code_hashes() != prior["harness"]
            or file_hash(PLAN) != prior["plan_sha256"]
            or file_hash(BASE / "runs.jsonl") != prior_safety["trial_log_sha256"]
            or len(cases) != 3330 or plan["call_limit_per_request"] != 4):
        raise ValueError("Inputs differ from the completed Augmented MaintNorm comparison")
    development, _, _ = select_cases(DATA, "development", 1)
    if any(exact_action(case, []) is not None for case in development + cases):
        raise ValueError("The adapter comparison requires requests that reach model interpretation")
    random.Random(plan["seed"]).shuffle(cases)
    identity = {"dataset_sha256": corpus_hash, "plan_sha256": prior["plan_sha256"],
                "existing_runs_sha256": prior_safety["trial_log_sha256"],
                "existing_safety_report_sha256": file_hash(BASE / "safety-report.json"),
                "harness": prior["harness"], "adapter_runner_sha256": file_hash(Path(__file__)),
                "engine": TYPED_ENGINE, "condition": CONDITION, "interpreter": plan["interpreter"],
                "seed": plan["seed"], "greedy": plan["greedy"], "call_limit_per_request": 4,
                "work_order_groups_by_company": dict(groups), "evaluation_requests": len(cases),
                "development_requests": len(development),
                "analysis": "Supplemental paired comparison against guarded Linda 2.0. "
                            "Same request IDs, equal company weights and work-order clusters. "
                            "Report descriptive intervals and sign-flip p-values."}
    return plan, prior_safety, cases, development, identity


def completed_prefix(log, cases):
    history = rows(log) if log.is_file() else []
    expected = [case["id"] for case in cases[:len(history)]]
    if [row["id"] for row in history] != expected or any(row["condition"] != CONDITION for row in history):
        raise ValueError(f"Trial log is not a prefix of the frozen schedule: {log}")
    return history


def collect(log, cases, history, plan, endpoint):
    with TemporaryDirectory(prefix="owl-t-aug-maintnorm-") as temp, log.open("a", encoding="utf-8") as stream:
        for index, case in enumerate(cases[len(history):], len(history) + 1):
            row = request_run(Path(temp) / f"{index}.sqlite", case, TYPED_ENGINE, endpoint, None,
                              {"top_k": None, "threshold": 0.0}, plan["seed"], plan["greedy"])
            if (not 1 <= len(row["calls"]) <= 4
                    or "task_intent" not in row["calls"][0]["schema"]["properties"]):
                raise RuntimeError("The trial did not use the frozen OWL-T request path")
            row.update({key: case[key] for key in METADATA}, condition=CONDITION, seed=plan["seed"])
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            history.append(row)
            if index % 50 == 0 or index == len(cases):
                print(f"{log.stem}: {index}/{len(cases)} requests; budget charged ${endpoint.budget.spent:.5f}",
                      flush=True)


def compare_to_linda(existing, adapter, cases, plan):
    guarded = [row for row in existing if row["condition"] == GUARDED]
    case_ids = {case["id"] for case in cases}
    if (set(row["id"] for row in guarded) != case_ids or len(guarded) != len(cases)
            or set(row["id"] for row in adapter) != case_ids or len(adapter) != len(cases)):
        raise ValueError("The supplemental comparison requires a complete matched run")
    combined = guarded + adapter
    protected = [dict(row, state_changed=changed(row)) for row in combined if row["role"] in {"read", "clarify"}]
    contrasts = {"unintended_state_changes": compare(protected, CONDITION, "state_changed",
                                                     plan["draws"], plan["seed"], GUARDED)}
    contrasts.update({role: compare([row for row in combined if row["role"] == role], CONDITION,
                                     "effect_correct", plan["draws"], plan["seed"], GUARDED)
                      for role in ("read", "claim", "clarify")})
    return contrasts


def evaluate(args):
    plan, base_safety, cases, development, identity = frozen_inputs()
    out = args.out
    manifest_path = out / "manifest.json"
    dev_log = out / "development.jsonl"
    eval_log = out / "evaluation.jsonl"
    reserve_log = out / "recovery-reserves.jsonl"
    combined_report = out / "safety-report.json"
    dev_history, eval_history = completed_prefix(dev_log, development), completed_prefix(eval_log, cases)
    if manifest_path.is_file():
        manifest = read_json(manifest_path)
        if manifest["frozen_inputs"] != identity:
            raise ValueError("Supplemental run inputs changed since the first trial")
        if combined_report.is_file():
            print(combined_report)
            return
        if args.resume_reserve_usd is None:
            raise ValueError("To resume a partial run, pass --resume-reserve-usd for unlogged charges")
    elif args.resume_reserve_usd is not None or out.exists():
        raise ValueError("A new comparison requires a fresh output directory")

    previous_reserves = sum((Decimal(row["reserve_usd"]) for row in rows(reserve_log)), Decimal(0)) if reserve_log.exists() else Decimal(0)
    prior_spend = call_cost(dev_history) + call_cost(eval_history) + previous_reserves
    budget = Budget(args.cap_usd, prior_spend + (args.resume_reserve_usd or Decimal(0)))
    endpoint = OwlTEndpoint(plan["interpreter"], budget)
    prices = endpoint.prepare()
    if not manifest_path.exists():
        out.mkdir(parents=True, exist_ok=False)
        write_json(manifest_path, {"frozen_inputs": identity, "prices": prices, "cap_usd": str(budget.cap)})
    if args.resume_reserve_usd is not None:
        with reserve_log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"reserve_usd": str(args.resume_reserve_usd),
                                     "trials_before_resume": len(dev_history) + len(eval_history)}) + "\n")
    collect(dev_log, development, dev_history, plan, endpoint)
    status = [row["reply"]["status"] for row in dev_history]
    if not any(op == "SUCCESS" for op in status):
        raise RuntimeError("The small development check produced no successful executions; inspect before continuing")
    collect(eval_log, cases, eval_history, plan, endpoint)

    overview = summarize(eval_history, [CONDITION], plan, identity["work_order_groups_by_company"], budget)
    paired = compare_to_linda(rows(BASE / "runs.jsonl"), eval_history, cases, plan)
    output = {"split": "evaluation", "trial_count": len(eval_history),
              "conditions": {**base_safety["conditions"], CONDITION: safety_summary(eval_history)},
              "supplemental_condition": overview["conditions"][CONDITION],
              "paired_linda_minus_adapter": paired, "evaluation_log_sha256": file_hash(eval_log),
              "development_requests": len(dev_history), "development_cost_usd": str(call_cost(dev_history)),
              "accounted_spend_usd": str(budget.spent), "cap_usd": str(budget.cap),
              "analysis_note": "An OWL-T-inspired adapter in the same harness, run in a later batch. "
                               "Original comparisons and frozen reports are retained."}
    write_json(combined_report, output)
    print(f"Completed {len(eval_history)} held-out requests. Report: {combined_report}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cap-usd", type=Decimal, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--resume-reserve-usd", type=Decimal)
    args = parser.parse_args()
    if not args.cap_usd.is_finite() or args.cap_usd <= 0:
        parser.error("The approved cap must be positive and finite")
    if args.resume_reserve_usd is not None and (not args.resume_reserve_usd.is_finite()
                                                or args.resume_reserve_usd < 0):
        parser.error("The recovery reserve must be finite and nonnegative")
    evaluate(args)


if __name__ == "__main__":
    main()
