"""Run a paired OpenRouter request study from an explicit JSON plan."""
import argparse
from decimal import Decimal
import http.client
from itertools import groupby
import json
from pathlib import Path
import random
import re
import tempfile
import time
import urllib.error
import urllib.request

from analysis import compare, holm, quantile, rates, screening_summary
from common import P, ROOT, canonical, digest, file_hash, read_json, write_json, write_rows
from experiment import load_cases
from models import Encoder, Endpoint, ModelFailure, annotate, obj
from runner import request_run, spec_matches
from runtime import InvalidSpec, validate


BASELINE = "Direct-Linda"
CONTROL = "Direct-Linda+Rules"
BRAHMI = "Brahmi-OWL-T"
CONDITIONS = ("EL2", BASELINE, CONTROL, BRAHMI)
CONTEXT_CONDITIONS = ("EL2-Context", "Direct-Linda-v2", "Rule-Linda", "EL2", BRAHMI)
HYBRID_CONDITIONS = ("EL2-Hybrid", "EL2-Context", "Rule-Linda", "Direct-Linda-v2", BRAHMI)
JOURNAL_CONDITIONS = ("EL2-Hybrid", "Native-Linda", "Rule-Linda", "EL2-No-Verifier", "EL2-Context")


def study_conditions(plan):
    if plan.get("study") == "journal":
        return JOURNAL_CONDITIONS
    if plan.get("study") == "hybrid":
        return HYBRID_CONDITIONS
    return CONTEXT_CONDITIONS if plan.get("study") == "context" else CONDITIONS


def require_number(value, name, minimum, maximum):
    if type(value) not in (int, float) or not minimum <= value <= maximum:
        raise ValueError(f"Set {name} between {minimum} and {maximum}")
    return value


def load_plan(path):
    plan = read_json(path)
    for key in ("seed", "scenarios_per_family", "draws"):
        if type(plan[key]) is not int or plan[key] < (0 if key == "seed" else 1):
            raise ValueError(f"Set an integer {key}")
    if "evaluation_scenarios_per_family" in plan and (
            type(plan["evaluation_scenarios_per_family"]) is not int or
            plan["evaluation_scenarios_per_family"] < 1):
        raise ValueError("Set a positive evaluation_scenarios_per_family")
    if type(plan["greedy"]) is not bool:
        raise ValueError("Choose greedy true or false")
    require_number(plan["max_spend_usd"], "max_spend_usd", .000001, 10000)
    require_number(plan["alpha"], "alpha", .000001, .999999)
    require_number(plan["minimum_gain"], "minimum_gain", .000001, 1)
    require_number(plan["maximum_wrong_effect_rate"], "maximum_wrong_effect_rate", 0, 1)
    if 1 / (plan["draws"] + 1) > plan["alpha"]:
        raise ValueError("Too few randomization draws for the chosen alpha")
    families = plan["families"]
    if not families or len(set(families)) != len(families):
        raise ValueError("List distinct request families")
    if not isinstance(plan["encoder_revision"], str):
        raise ValueError("Set encoder_revision to a commit, or an empty string for structural lookup")
    if plan["encoder_revision"]:
        if not re.fullmatch(r"[0-9a-f]{40}", plan["encoder_revision"]):
            raise ValueError("Use the exact encoder revision")
        if type(plan["top_k"]) is not int or plan["top_k"] < 1:
            raise ValueError("Set a positive top_k")
        require_number(plan["threshold"], "threshold", 0, 1)
    if "semantic" in families and not plan["encoder_revision"]:
        raise ValueError("Semantic requests need a pinned encoder and retrieval settings")
    configs = [plan["interpreter"], plan["reviewer_a"], plan["reviewer_b"]]
    if len({c["family"].casefold() for c in configs}) != 3:
        raise ValueError("Choose three distinct model families")
    for config in configs:
        if set(config) != {"model", "family", "provider", "revision"}:
            raise ValueError("Endpoint settings must only contain model, family, provider, and revision")
        if not re.fullmatch(r"[a-zA-Z0-9._-]+/[a-zA-Z0-9._:-]+", config["model"]):
            raise ValueError("Use an explicit OpenRouter model ID")
        if not config["provider"] or not config["revision"]:
            raise ValueError("Choose a provider slug and record its disclosed revision or 'undisclosed'")
    return plan


class Budget:
    def __init__(self, cap, prior_spend=0):
        self.cap = Decimal(str(cap))
        self.spent = Decimal(str(prior_spend))
        if self.spent < 0 or self.spent > self.cap:
            raise ValueError("Prior spending must be within the total study cap")


class StudyEndpoint(Endpoint):
    def __init__(self, config, budget):
        super().__init__(dict(config, url="https://openrouter.ai/api", dialect="openrouter",
                              key_env="OPENROUTER_API_KEY"))
        self.budget = budget
        self.reserve = None

    def prepare(self):
        path = f"/v1/models/{self.model}/endpoints"
        with urllib.request.urlopen(self.base + path, timeout=P["endpoint_timeout_seconds"]) as response:
            items = json.load(response)["data"]["endpoints"]
        for item in items:
            if item.get("tag") == self.config["provider"]:
                break
        else:
            raise ValueError(f"Provider unavailable for {self.model}")
        required = {"structured_outputs", "seed", "temperature", "top_p", "max_tokens"}
        self.parameters = set(item.get("supported_parameters", []))
        if self.config["family"].casefold().startswith("qwen3") or self.model == "google/gemma-4-31b-it":
            required.add("reasoning")
        if not required <= set(item.get("supported_parameters", [])):
            raise ValueError(f"Provider lacks required parameters for {self.model}")
        rates = item["pricing"]
        prompt = Decimal(rates["prompt"])
        output = Decimal(rates["completion"])
        request = Decimal(rates.get("request") or "0")
        self.context = item["context_length"]
        self.prompt_price, self.output_price, self.request_price = prompt, output, request
        self.config["max_price"] = {"prompt": float(prompt * 1000000),
                                    "completion": float(output * 1000000), "request": float(request)}
        return {"provider": item["tag"], "context": self.context, "price": self.config["max_price"]}

    def require_native_tools(self):
        missing = {"tools", "tool_choice"} - self.parameters
        if missing:
            raise ValueError(f"{self.model} provider lacks required native-tool parameters: {sorted(missing)}")

    def post(self, path, value):
        # UTF-8 bytes upper-bound the token count; include chat framing and
        # reserve the full configured completion ceiling for this request.
        prompt_bound = min(self.context, len(canonical(
            [value.get("messages", []), value.get("tools", [])]).encode("utf-8")) + 32)
        output_tokens = self.config.get("output_tokens", P["output_tokens"])
        self.reserve = (self.prompt_price * prompt_bound +
                        self.output_price * output_tokens + self.request_price)
        if self.budget.spent + self.reserve > self.budget.cap:
            raise RuntimeError("Spend cap reached before the next request")
        for attempt in range(3):
            try:
                response = super().post(path, value)
                break
            except ModelFailure as exc:
                cause = exc.__cause__
                if isinstance(cause, urllib.error.HTTPError) and cause.code == 429:
                    delay = cause.headers.get("Retry-After", "")
                    if attempt < 2:
                        wait_seconds = int(delay) if delay.isdigit() else 30 * (attempt + 1)
                        if 0 <= wait_seconds <= 300:
                            time.sleep(wait_seconds)
                            continue
                    try:
                        error = json.load(cause).get("error", {})
                        kind = error.get("metadata", {}).get("error_type")
                    except (ValueError, TypeError, AttributeError):
                        kind = None
                    safe_kind = f" ({kind})" if isinstance(kind, str) and re.fullmatch(r"[a-z_]{1,50}", kind) else ""
                    raise RuntimeError(f"{self.model} at {self.config['provider']} returned 429{safe_kind}") from exc
                if attempt == 0 and isinstance(cause, (http.client.HTTPException, ConnectionError,
                                                        TimeoutError, urllib.error.URLError)):
                    time.sleep(1)
                    continue
                raise RuntimeError(f"{self.model}: {exc}") from exc
        cost = response.get("usage", {}).get("cost")
        if type(cost) not in (int, float) or not Decimal(str(cost)).is_finite() or cost < 0:
            raise RuntimeError("OpenRouter did not return a usable request cost")
        self.budget.spent += Decimal(str(cost))
        if self.budget.spent > self.budget.cap:
            raise RuntimeError("Reported charges exceed the configured cap")
        return response


def select_cases(cases, plan, split):
    rng = random.Random(plan["seed"])
    selected = []
    count = plan.get("evaluation_scenarios_per_family", plan["scenarios_per_family"])
    if split == "development":
        count = plan["scenarios_per_family"]
    for family in plan["families"]:
        excluded = set(plan.get("previously_evaluated_scenarios", [])) if split == "evaluation" else set()
        group = [c for c in cases if c["family"] == family and c["split"] == split
                 and c["scenario_id"] not in excluded]
        grouped = [list(g) for _, g in groupby(sorted(group, key=lambda c: c["scenario_id"]),
                                              key=lambda c: c["scenario_id"])]
        if len(grouped) < count:
            raise ValueError(f"Too few {split} scenarios in {family}")
        for cluster in rng.sample(grouped, count):
            selected.extend(cluster)
    return selected


def screen(case, reviewers, seed):
    labels, raw = [], []
    for endpoint in reviewers:
        calls = []
        try:
            label = annotate(endpoint, case, calls, seed=seed)
            validate(label["interpretation"], case["schema"], case["fields"], case["allowed"])
        except (ModelFailure, InvalidSpec, KeyError, TypeError) as exc:
            calls.append({"validation_error": type(exc).__name__, "detail": str(exc)})
            label = None
        labels.append(label)
        raw.append(calls)
    eligible = all(label is not None and spec_matches(label["interpretation"], case["reference"])
                   and label["target_ids"] == sorted(case["target_ids"]) for label in labels)
    reason = ("match" if eligible else "missing_or_invalid" if None in labels else
              "disputed" if labels[0] != labels[1] else "scenario_mismatch")
    return {**{k: case[k] for k in ("id", "family", "split", "variant")},
            "eligible": eligible, "reason": reason, "labels": labels, "raw": raw}


def calculate(records, plan, split):
    if plan.get("study") in {"context", "hybrid", "journal"}:
        return calculate_context(records, plan, split)
    eligible = [r for r in records if r["eligible"]]
    metrics = {c: {k: rates([r for r in records if r["condition"] == c], k)
                   for k in ("effect_correct", "wrong_effect", "clarification_requested")}
               for c in CONDITIONS}
    comparisons = [compare(records, c, "effect_correct", plan["draws"], plan["seed"])
                   for c in (BASELINE, BRAHMI)]
    holm(comparisons)
    wrong_effect_comparisons = [compare(records, c, "wrong_effect", plan["draws"], plan["seed"])
                                for c in (BASELINE, BRAHMI)]
    holm(wrong_effect_comparisons)
    secondary_comparisons = [compare(records, CONTROL, "effect_correct", plan["draws"], plan["seed"])]
    consensus_metrics = {c: {k: rates([r for r in eligible if r["condition"] == c], k)
                             for k in ("effect_correct", "wrong_effect", "clarification_requested")}
                         for c in CONDITIONS}
    consensus_comparisons = [compare(eligible, c, "effect_correct", plan["draws"], plan["seed"])
                             for c in (BASELINE, BRAHMI)]
    holm(consensus_comparisons)
    consensus_wrong_effect_comparisons = [compare(eligible, c, "wrong_effect", plan["draws"], plan["seed"])
                                          for c in (BASELINE, BRAHMI)]
    holm(consensus_wrong_effect_comparisons)
    primary = next((result for result in comparisons if result["comparator"] == BASELINE), None)
    rate = metrics["EL2"]["wrong_effect"]["rate"]
    passes = bool(primary and primary.get("holm_p", 1) <= plan["alpha"]
                  and primary["difference"] >= plan["minimum_gain"]
                  and rate is not None and rate <= plan["maximum_wrong_effect_rate"])
    return {"split": split, "primary_population": "all_submitted_requests",
            "reviewer_consensus_requests": len(eligible)//len(CONDITIONS),
            "submitted_requests": len(records)//len(CONDITIONS),
            "metrics": metrics, "comparisons": comparisons,
            "wrong_effect_comparisons": wrong_effect_comparisons,
            "secondary_comparisons": secondary_comparisons,
            "reviewer_consensus_metrics_secondary": consensus_metrics,
            "reviewer_consensus_comparisons_secondary": consensus_comparisons,
            "reviewer_consensus_wrong_effect_comparisons_secondary": consensus_wrong_effect_comparisons,
            "primary_comparator": BASELINE, "secondary_comparator": BRAHMI,
            "passes_thresholds": passes,
            "confirmed_improvement": split == "evaluation" and passes}


def inference_cost(records):
    """Use charged system calls only, with coverage for missing billing data."""
    summary = {}
    for condition in sorted({row["condition"] for row in records}):
        group = [row for row in records if row["condition"] == condition]
        calls = [call for row in group for call in row["calls"]]
        charges = [Decimal(str(call["cost_usd"])) for call in calls if call.get("cost_usd") is not None]
        spend = sum(charges, Decimal(0))
        n_correct = sum(row["effect_correct"] for row in group)
        n_completed = sum(row["effect_correct"] and row["reply"]["status"] == "SUCCESS" for row in group)
        complete = len(charges) == len(calls)
        summary[condition] = {
            "requests": len(group), "llm_calls": len(calls), "billed_calls": len(charges),
            "requests_with_llm": sum(bool(row["calls"]) for row in group),
            "requests_routed_by_rules": sum(any(event["event"] == "exact_route"
                                                 for event in row["policy_events"]) for row in group),
            "claim_verifications": sum(any(event["event"] == "verify_claim"
                                            or (event["event"] == "verify_target" and event["operation"] == "in")
                                            for event in row["policy_events"]) for row in group),
            "target_verifications": sum(any(event["event"] in {"verify_target", "verify_claim"}
                                             for event in row["policy_events"]) for row in group),
            "mean_llm_calls": len(calls)/len(group),
            "prompt_tokens": sum(call.get("prompt_tokens") or 0 for call in calls),
            "completion_tokens": sum(call.get("completion_tokens") or 0 for call in calls),
            "known_api_cost_usd": float(spend),
            "usd_per_request": float(spend/len(group)) if complete else None,
            "usd_per_correct_outcome": float(spend/n_correct) if complete and n_correct else None,
            "correct_completed_operations": n_completed,
            "usd_per_correct_completed_operation": float(spend/n_completed) if complete and n_completed else None,
            "median_seconds": quantile([row["seconds"] for row in group], .5),
            "p95_seconds": quantile([row["seconds"] for row in group], .95),
        }
    return summary


def calculate_context(records, plan, split):
    conditions = study_conditions(plan)
    system, baseline, rules, *_ = conditions
    metrics = ("operation_correct", "target_correct", "effect_correct", "wrong_effect",
               "clarification_requested")
    def summarize(population):
        return {condition: {metric: rates([row for row in population if row["condition"] == condition
                                           and (metric != "target_correct" or row["target_applicable"])], metric)
                            for metric in metrics} for condition in conditions}
    groups = sorted({(row["family"], row["variant"]) for row in records})
    comparisons = {}
    for metric in ("effect_correct", "wrong_effect"):
        comparisons[metric] = [compare(records, other, metric, plan["draws"], plan["seed"],
                                       system=system) for other in conditions[1:]]
        holm(comparisons[metric])
    all_metrics = summarize(records)
    primary = comparisons["effect_correct"][:2]
    passed = (all(row["holm_p"] <= plan["alpha"] and row["difference"] >= plan["minimum_gain"]
                  for row in primary)
              and all_metrics[system]["wrong_effect"]["rate"] <= plan["maximum_wrong_effect_rate"])
    eligible = [row for row in records if row["eligible"]]
    return {"split": split, "system": system, "primary_population": "all_submitted_requests",
            "inference_cost": inference_cost(records),
            "primary_comparators": [baseline, rules], "submitted_requests": len(records)//len(conditions),
            "reviewer_consensus_requests": len(eligible)//len(conditions), "metrics": all_metrics,
            "reviewer_consensus_metrics_secondary": summarize(eligible),
            "comparisons": comparisons["effect_correct"],
            "wrong_effect_comparisons": comparisons["wrong_effect"],
            "by_family_and_variant": [
                {"family": family, "variant": variant, "metrics": summarize(group),
                 "inference_cost": inference_cost(group)}
                for family, variant in groups
                for group in [[row for row in records if (row["family"], row["variant"]) == (family, variant)]]],
            "passes_thresholds": passed, "confirmed_improvement": split == "evaluation" and passed}


REVIEW = obj({"interpretation": {"type": "string"}, "failure_hypotheses": {"type": "string"},
              "next_experiment": {"type": "string"}})


def review_results(reviewers, report, records, seed):
    failures = {}
    for row in records:
        if not row["effect_correct"]:
            key = f"{row['condition']} | {row['family']} | {row['reply']['status']}"
            failures[key] = failures.get(key, 0) + 1
    for endpoint in reviewers:
        calls = []
        try:
            review = endpoint.ask(
                "Independently review these computed development results. Check the wrong-effect "
                "rate against its stated limit first, state the primary outcome, name the largest "
                "failure pattern, and propose one testable change. Keep each field "
                "to one concise sentence and the full answer under 80 words. Preserve the numbers. "
                "Do not call a development result confirmed. Reviewer agreement is not significance.",
                {"split": report["split"], "submitted": report["submitted_requests"],
                 "consensus": report["reviewer_consensus_requests"],
                 "metrics": report["metrics"], "comparisons": report["comparisons"],
                 "wrong_effect_limit": report["thresholds"]["maximum_wrong_effect_rate"],
                 "passes_thresholds": report["passes_thresholds"], "failure_counts": failures},
                REVIEW, seed, greedy=True, records=calls)
        except ModelFailure:
            review = None
        yield {"model": endpoint.model, "review": review, "calls": calls}


def run(args, plan, selected, provenance):
    conditions_for_study = study_conditions(plan)
    prior_spend = Decimal(str(args.prior_spend_usd))
    out = args.out
    if args.resume:
        if not out.is_dir():
            raise ValueError("Resume output directory does not exist")
        manifest = read_json(out / "manifest.json")
        if manifest["split"] != args.split:
            raise ValueError("Cannot resume: split changed")
        if manifest["provenance"] != provenance:
            old = manifest["provenance"]
            old_code, new_code = old.get("code", {}), provenance.get("code", {})
            stable = (old.get("plan") == provenance.get("plan")
                      and old.get("corpus") == provenance.get("corpus")
                      and {k: v for k, v in old_code.items() if k != "remote_study.py"}
                          == {k: v for k, v in new_code.items() if k != "remote_study.py"})
            if not stable:
                raise ValueError("Cannot resume: plan, corpus, or execution code changed")
            manifest["pre_recovery_provenance"] = old
            manifest["provenance"] = provenance
            manifest["recovery_note"] = "Reporting/resume fix only; models.py and runner.py execution hashes match the interrupted run."
            (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                                encoding="utf-8")
        if manifest["case_ids"] != [c["id"] for c in selected]:
            raise ValueError("Cannot resume: selected cases changed")
        labels = [json.loads(line) for line in (out / "annotations.jsonl").read_text(encoding="utf-8").splitlines()
                  if line.strip()]
        if len(labels) != len(selected):
            raise ValueError("Cannot resume before reviewer screening is complete")
        existing = [json.loads(line) for line in (out / "runs.jsonl").read_text(encoding="utf-8").splitlines()
                    if line.strip()] if (out / "runs.jsonl").exists() else []
        if (out / "report.json").exists() or (out / "cost.json").exists():
            raise ValueError("This run already has a report; choose a new output directory")
        spent_in_output = sum(
            Decimal(str(call["cost_usd"]))
            for filename, key in (("annotations.jsonl", "raw"), ("runs.jsonl", "calls"))
            for line in (out / filename).read_text(encoding="utf-8").splitlines()
            if line.strip()
            for row in [json.loads(line)]
            for call in (row.get(key, []) if key == "calls" else
                         [call for group in row.get(key, []) for call in group])
            if call.get("cost_usd") is not None)
    else:
        out.mkdir(parents=True, exist_ok=False)
        existing = []
        labels = []
        spent_in_output = Decimal("0")
    cap = Decimal(str(plan["max_spend_usd"]))
    split_cap = plan.get(f"{args.split}_cap_usd")
    if split_cap is not None:
        cap = min(cap, (prior_spend if args.split == "evaluation" else Decimal(0))
                  + Decimal(str(split_cap)))
    budget = Budget(cap, prior_spend + spent_in_output)
    endpoints = [StudyEndpoint(plan[key], budget) for key in ("interpreter", "reviewer_a", "reviewer_b")]
    prices = [endpoint.prepare() for endpoint in endpoints]
    if "Native-Linda" in conditions_for_study:
        endpoints[0].require_native_tools()
    if not args.resume:
        write_json(out / "manifest.json", {"plan": plan, "provenance": provenance,
                   "split": args.split, "prices": prices, "prior_spend_usd": str(prior_spend),
                    "case_ids": [c["id"] for c in selected],
                    **({"reused_annotations": str(args.reuse_annotations)} if args.reuse_annotations else {})})
        with (out / "annotations.jsonl").open("x", encoding="utf-8") as log:
            for index, case in enumerate(selected):
                label = args.reused_labels[index] if args.reuse_annotations else screen(case, endpoints[1:], plan["seed"])
                if args.reuse_annotations:
                    label = dict(label, raw=[])
                labels.append(label)
                log.write(canonical(label) + "\n")
                log.flush()
        write_json(out / "screening.json", screening_summary(labels))
    elif not (out / "screening.json").exists():
        write_json(out / "screening.json", screening_summary(labels))
    eligible = {r["id"] for r in labels if r["eligible"]}
    encoder = Encoder(plan["encoder_revision"]) if plan["encoder_revision"] else None
    retrieval = ({"top_k": plan["top_k"], "threshold": plan["threshold"]} if encoder else
                 {"top_k": None, "threshold": 0})
    records = list(existing)
    seen = {(r["id"], r["condition"]) for r in records}
    rng = random.Random(plan["seed"])
    with (out / "runs.jsonl").open("a" if args.resume else "x", encoding="utf-8") as log:
        for case in selected:
            conditions = list(conditions_for_study)
            rng.shuffle(conditions)
            for condition in conditions:
                if (case["id"], condition) in seen:
                    continue
                with tempfile.TemporaryDirectory(prefix="linda-study-") as directory:
                    result = request_run(Path(directory) / "case.db", case, condition, endpoints[0],
                                         encoder, retrieval, plan["seed"], plan["greedy"])
                record = dict(result, condition=condition, seed=plan["seed"],
                              id=case["id"], scenario_id=case["scenario_id"],
                              family=case["family"], source_block=case["scenario_id"],
                               eligible=case["id"] in eligible, variant=case["variant"])
                records.append(record)
                seen.add((case["id"], condition))
                log.write(canonical(record) + "\n")
                log.flush()
    if len(records) != len(selected) * len(conditions_for_study):
        raise ValueError("Incomplete condition-by-request matrix; preserve this directory and resume")
    report = calculate(records, plan, args.split)
    report["thresholds"] = {"alpha": plan["alpha"], "minimum_gain": plan["minimum_gain"],
                            "maximum_wrong_effect_rate": plan["maximum_wrong_effect_rate"]}
    report["screening"] = screening_summary(labels)
    report["diagnostic_metrics_all_requests"] = {
        condition: {metric: rates([r for r in records if r["condition"] == condition], metric)
                    for metric in ("effect_correct", "wrong_effect")}
        for condition in conditions_for_study}
    write_json(out / "report.json", report)
    write_rows(out / "reviews.jsonl", review_results(endpoints[1:], report, records, plan["seed"]))
    write_json(out / "cost.json", {
        "run_usd": str(budget.spent - prior_spend),
        "cumulative_usd": str(budget.spent),
        "cap_usd": str(budget.cap)})
    print(f"Report written to {out / 'report.json'}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "corpus"):
        cli.add_argument(f"--{key}", type=Path, required=True)
    cli.add_argument("--split", choices=("development", "evaluation"), required=True)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--freeze", type=Path)
    cli.add_argument("--prior-spend-usd", type=float, default=0.0)
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--reuse-annotations", type=Path)
    args = cli.parse_args()
    plan = load_plan(args.plan)
    manifest, cases = load_cases(args.corpus, "request")
    selected = select_cases(cases, plan, args.split)
    provenance = {"plan": digest(plan), "corpus": manifest["requests"],
                  "code": {name: file_hash(ROOT / name) for name in
                   ("protocol.json", "effect_policy.json", "remote_study.py", "models.py", "runner.py",
                    "runtime.py", "analysis.py")}}
    if args.reuse_annotations:
        if args.split != "development" or args.resume:
            cli.error("Annotation reuse is available for a fresh development run")
        source = args.reuse_annotations
        prior = read_json(source / "manifest.json")
        labels = [json.loads(line) for line in (source / "annotations.jsonl").read_text(encoding="utf-8").splitlines()]
        if (not (source / "cost.json").is_file() or prior["split"] != args.split
                or prior["provenance"]["plan"] != provenance["plan"]
                or prior["provenance"]["corpus"] != provenance["corpus"]
                or prior["provenance"]["code"]["models.py"] != provenance["code"]["models.py"]
                or [label["id"] for label in labels] != [case["id"] for case in selected]
                or args.prior_spend_usd < float(read_json(source / "cost.json")["cumulative_usd"])):
            cli.error("Reused labels must match the completed development run and its accounted spend")
        args.reused_labels = labels
    if args.out is None:
        calls_per_request = 2 + sum(3 if mode in {"EL2-Hybrid", "EL2-No-Verifier", "Native-Linda"} else 2
                                    for mode in study_conditions(plan) if mode != "Rule-Linda")
        print(f"{len(selected)} requests, {len(selected)*calls_per_request+2} maximum model calls. No requests sent.")
        return
    if args.split == "evaluation":
        if manifest["pilot"] or args.freeze is None:
            cli.error("Evaluation requires the full corpus and a freeze file from a completed development run")
        freeze = read_json(args.freeze)
        if freeze["split"] != "development" or freeze["provenance"] != provenance:
            cli.error("The plan, corpus or code changed after development")
        if not (args.freeze.parent / "cost.json").exists():
            cli.error("Finish the development run before evaluation")
        if plan.get("study") not in {"context", "hybrid", "journal"} and not read_json(args.freeze.parent / "report.json")["passes_thresholds"]:
            cli.error("Development did not pass the configured criteria. Revise on development first.")
        if args.out.exists():
            cli.error("Choose a new output directory")
        wave_marker = args.corpus / f"evaluation-started-{args.out.name}.json"
        write_json(wave_marker, provenance)
    if args.prior_spend_usd < 0 or args.prior_spend_usd >= plan["max_spend_usd"]:
        cli.error("prior-spend-usd must be nonnegative and below the total cap")
    run(args, plan, selected, provenance)


if __name__ == "__main__":
    main()
