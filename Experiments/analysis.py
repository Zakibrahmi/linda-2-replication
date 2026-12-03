"""Scenario-clustered summaries, paired intervals and tests, and RQ1 screening."""
from collections import Counter, defaultdict
import random
import statistics

from common import P, canonical, file_hash, read_json, rows


def mean(values):
    values = list(values)
    return statistics.fmean(values) if values else None


def quantile(values, probability):
    values = sorted(values)
    if not values:
        return None
    pos = probability * (len(values) - 1)
    low = int(pos)
    high = min(low + 1, len(values) - 1)
    return values[low] + (pos - low) * (values[high] - values[low])


def rates(rows, field):
    return {"numerator": sum(bool(row.get(field)) for row in rows), "denominator": len(rows),
            "rate": mean(bool(row.get(field)) for row in rows)}


def screening_summary(records):
    complete = [r for r in records if all(r["labels"])]
    field_agreement = {}
    for field in ("operation", "constraints", "payload", "wait_ms"):
        a = [canonical(r["labels"][0]["interpretation"].get(field)) for r in complete]
        b = [canonical(r["labels"][1]["interpretation"].get(field)) for r in complete]
        raw = mean(x == y for x, y in zip(a, b))
        n = len(a)
        ca, cb = Counter(a), Counter(b)
        chance = sum(ca[k] * cb[k] for k in ca) / n**2 if n else None
        field_agreement[field] = {"pairs": n, "agreement": raw,
                                  "kappa": (raw - chance) / (1 - chance) if n and chance < 1 else None,
                                  "support_a": dict(ca), "support_b": dict(cb)}
    grouped = defaultdict(list)
    for r in records:
        grouped[(r["split"], r["family"], r["variant"])].append(r)
    jaccards = []
    for r in complete:
        left, right = (set(label["target_ids"]) for label in r["labels"])
        jaccards.append(len(left & right) / len(left | right) if left | right else 1)
    return {"submitted": len(records), "paired_labels": len(complete),
            "eligible": sum(r["eligible"] for r in records), "field_agreement": field_agreement,
            "target_jaccard": mean(jaccards),
            "breakdown": [{"split": split, "family": family, "variant": variant,
                           **rates(rs, "eligible"), "reasons": dict(Counter(r["reason"] for r in rs))}
                          for (split, family, variant), rs in sorted(grouped.items())]}


def summarize_group(group, suite):
    duration = [r["seconds"] for r in group]
    memory = [s["runner_rss_bytes"] + s["server_tree_rss_bytes"] for r in group
              for s in (r.get("resource_before"), r.get("resource_after")) if s]
    result = {"runs": len(group), "scenario_count": len({r["scenario_id"] for r in group}),
              "total_tokens": sum(r["tokens"] for r in group),
              "max_sampled_combined_rss_bytes": max(memory) if memory else None,
              "latency_seconds": {f"p{p}": quantile(duration, p / 100) for p in (50, 95, 99)}}
    if suite == "workflow":
        fields = ("workflow_complete", "violation_free_complete", "deadline_miss", "runtime_violation")
        return dict(result, **{key: rates(group, key) for key in fields})
    fields = ("operation_correct", "specification_correct", "effect_correct", "json_valid")
    result.update({key: rates(group, key) for key in fields})
    executed = [r for r in group if r["reply"]["status"] == "SUCCESS" and not r["clarified"]]
    tp = sum(r["clarification_requested"] and r["clarification_expected"] for r in group)
    result.update(coverage={"numerator": len(executed), "denominator": len(group),
                            "rate": len(executed)/len(group)},
                  risk={"numerator": sum(not r["effect_correct"] for r in executed),
                        "denominator": len(executed), "rate": mean(not r["effect_correct"] for r in executed)},
                  clarification_precision={"numerator": tp, "denominator": sum(
                      r["clarification_requested"] for r in group)},
                  clarification_recall={"numerator": tp, "denominator": sum(
                      r["clarification_expected"] for r in group)},
                  completion_after_clarification=rates([r for r in group if r["clarified"]], "effect_correct"),
                  retrieval={field: mean(r["retrieval"][field] for r in group if r["retrieval"] is not None)
                             for field in ("precision", "recall", "reciprocal_rank")},
                  statuses=dict(Counter(r["reply"]["status"] for r in group)))
    for key in ("clarification_precision", "clarification_recall"):
        counts = result[key]
        counts["rate"] = counts["numerator"]/counts["denominator"] if counts["denominator"] else None
    return result


def compare(records, challenger, metric, draws, seed, system="EL2"):
    pair_map = defaultdict(dict)
    for r in records:
        if r["condition"] in {system, challenger}:
            key = (r["family"], r["source_block"], r["scenario_id"], r["id"], r["seed"])
            if r["condition"] in pair_map[key]:
                raise ValueError(f"Duplicate pair member {key}")
            pair_map[key][r["condition"]] = r[metric]
    if not pair_map:
        return None
    if any(len(pair) != 2 for pair in pair_map.values()):
        raise ValueError(f"Unmatched runs for {system} versus {challenger}")
    scenarios = defaultdict(list)
    for (family, block, sid, _, _), pair in pair_map.items():
        scenarios[(family, block, sid)].append(float(pair[system]) - float(pair[challenger]))
    strata = defaultdict(lambda: defaultdict(list))
    for (family, block, _), differences in scenarios.items():
        strata[family][block].append(mean(differences))
    groups = [list(blocks.values()) for blocks in strata.values()]
    def aggregate(values):
        return mean(mean(d for block in family for d in block) for family in values)
    observed = aggregate(groups)
    rng = random.Random(seed)
    boot = [aggregate([rng.choices(family, k=len(family)) for family in groups]) for _ in range(draws)]
    # Flip all paired differences within a shared source block together.
    def shuffled():
        return [[[(d if sign else -d) for d in block]
                 for block, sign in zip(family, rng.choices([False, True], k=len(family)))]
                for family in groups]
    extreme = sum(abs(aggregate(shuffled())) >= abs(observed) - 1e-12 for _ in range(draws))
    return {"comparator": challenger, "metric": metric, "difference": observed,
            "ci95": [quantile(boot, .025), quantile(boot, .975)], "p": (extreme+1)/(draws+1),
            "pairs": len(pair_map), "scenarios": len(scenarios),
            "clusters_by_family": {family: len(blocks) for family, blocks in strata.items()}}


def holm(results):
    ordered = sorted(results, key=lambda r: r["p"])
    previous = 0
    for i, r in enumerate(ordered):
        previous = max(previous, min(1, (len(ordered) - i) * r["p"]))
        r["holm_p"] = previous


def analyze(directory, draws=None):
    manifest = read_json(directory / "manifest.json")
    done = read_json(directory / "complete.json")
    log = directory / "runs.jsonl"
    if done["sha256"] != file_hash(log):
        raise ValueError("Run log hash differs from completion record")
    records = rows(log)
    if len(records) != done["rows"]:
        raise ValueError("Unexpected run count")
    suite = manifest["suite"]
    summaries = []
    by_condition = defaultdict(list)
    for r in records:
        by_condition[(r["condition"], r["stratum"])].append(r)
    for (condition, stratum), group in sorted(by_condition.items()):
        families = defaultdict(list)
        for r in group:
            families[r["family"]].append(r)
        summaries.append({"condition": condition, "stratum": stratum,
                          "all": summarize_group(group, suite),
                          "families": {f: summarize_group(rs, suite) for f, rs in sorted(families.items())},
                          "schemas": {s: summarize_group([r for r in group if r["schema"] == s], suite)
                                      for s in sorted({r["schema"] for r in group})}})
    primary = [r for r in records if r["stratum"] == "primary"]
    present = {r["condition"] for r in primary}
    metric = "specification_correct" if suite == "request" else "violation_free_complete"
    comparisons = []
    secondary = None
    if "EL2" in present and not manifest["smoke"] and not manifest.get("remote_pilot"):
        for control in ("Direct-Linda", "Blackboard", "Transactional-Store", "Direct-Linda+Rules"):
            if control in present:
                result = compare(primary, control, metric, draws or P["bootstrap_draws"], P["design_seed"])
                if control == "Direct-Linda+Rules":
                    secondary = result
                else:
                    comparisons.append(result)
        holm(comparisons)
    return {"suite": suite, "smoke": manifest["smoke"], "split": manifest["split"],
            "remote_pilot": manifest.get("remote_pilot", False),
            "summaries": summaries, "comparisons": comparisons, "secondary": secondary}

