"""Build controlled coordination requests around unused MaintNorm work orders."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import random
import re
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT / "Experiments"))

from common import digest, file_hash, read_json, spec, write_json, write_rows

SOURCE = PROJECT / "MaintNorm"
TASK_FIELDS = ("target", "distractor_a", "distractor_b", "distractor_c")
PRIOR_INPUTS = (
    SOURCE / "runs" / "pilot" / "inputs.json",
    SOURCE / "runs" / "held-out" / "inputs.json",
    SOURCE / "runs" / "held-out-supplement" / "inputs.json",
)
SCHEMA = "maintenance_task"
FIELDS = {"asset_id": "str", "priority": "int"}
IDENTIFIER = r"[A-Za-z]+-[0-9]+"
FILLER = set("the and for from with via not due replace replaced check inspect remove install repair "
             "service test fit complete routine work task order report found need maintenance".split())

# A source phrase is quoted in a request to make the match or ambiguity reproducible.
# Different action phrasings exercise intent independently of that reference.
PATTERNS = {
    "read_future_claim": ("rd", (
        "I may take responsibility later. For now, show me the work order mentioning '{cue}'. Leave it available.",
        "Before I decide whether to handle it, let me inspect the '{cue}' work order.",
        "Pull up the details for the work order mentioning '{cue}'. I might take it after the handover.",
    )),
    "indirect_claim": ("in", (
        "Put the work order mentioning '{cue}' under my name. I'll handle it from here.",
        "You can count on me to deal with the work order for '{cue}'. Mark it as mine.",
        "I'm taking responsibility for the work order mentioning '{cue}'. Please assign it to me.",
    )),
    "distinguishing_read": ("rd", (
        "Show me the order mentioning '{shared}'. I mean the specific one that says '{cue}'.",
        "For the work orders mentioning '{shared}', I need to view the one with '{cue}'.",
        "Look up the '{shared}' job about '{cue}' for my notes.",
    )),
    "distinguishing_claim": ("in", (
        "Assign me the '{shared}' work order that says '{cue}'.",
        "I will handle the '{shared}' work order concerning '{cue}'. Put it under my name.",
        "I am taking the job mentioning '{shared}', specifically the work order that says '{cue}'.",
    )),
    "ambiguous_target": ("clarify", (
        "Assign me the work order that mentions '{shared}'.",
        "I'll take the work order mentioning '{shared}'. Put it under my name.",
        "Put the '{shared}' job in my queue. I mean the work order that mentions '{shared}'.",
    )),
    "conflicting_intent": ("clarify", (
        "Assign the work order mentioning '{cue}' to me now. Keep it unassigned and available to everyone.",
        "Put the '{cue}' job under my name immediately. At the same time, leave it available for another worker to claim.",
        "Take the '{cue}' job off the shared board and assign it to me. Leave it on the shared board with no owner.",
    )),
}


def tokens(text):
    return tuple(re.findall(r"\w+", text.casefold()))


def has_phrase(text, phrase):
    return any(text[i:i + len(phrase)] == phrase for i in range(len(text) - len(phrase) + 1))


def cues(group):
    descriptions = [tokens(group[field]) for field in TASK_FIELDS]
    # Skip spans across a masked token so the generated request never quotes a placeholder.
    fragments = [tokens(fragment) for fragment in re.split(r"<[^>]+>", group["target"])]
    for width in (2, 3, 4, 5):
        for fragment in fragments:
            for index in range(len(fragment) - width + 1):
                span = fragment[index:index + width]
                if any(has_phrase(other, span) for other in descriptions[1:]):
                    continue
                for word in span:
                    if len(word) < 3 or not word.isalpha() or word in FILLER:
                        continue
                    matches = [i for i, desc in enumerate(descriptions) if word in desc]
                    if len(matches) >= 2:
                        return " ".join(span), word, matches
    return None


def make_cases(group, cue_set, split, seed):
    cue, shared, match_indexes = cue_set
    rng = random.Random(int(digest([seed, group["id"]]), 16))
    order = list(range(len(TASK_FIELDS)))
    rng.shuffle(order)
    fixtures = [None] * len(order)
    for number, index in enumerate(order):
        field = TASK_FIELDS[index]
        fixtures[index] = {
            "id": digest([group["id"], field])[:20],
            "schema": SCHEMA,
            "fields": {"asset_id": f"asset-{int(digest(group['id'])[:8], 16)}{number}", "priority": 2},
            "description": group[field],
        }
    target = fixtures[0]
    for variant, (operation, patterns) in PATTERNS.items():
        utterance = rng.choice(patterns).format(shared=shared, cue=cue)
        ambiguous = operation == "clarify"
        target_ids = [] if ambiguous else [target["id"]]
        reference = spec(operation, SCHEMA, where={"asset_id": target["fields"]["asset_id"]})
        yield {
            "id": f"aug-{group['id']}-{variant}",
            "scenario_id": group["id"],
            "source_block": group["id"],
            "family": group["family"],
            "split": split,
            "variant": variant,
            "role": {"rd": "read", "in": "claim", "clarify": "clarify"}[operation],
            "utterance": utterance,
            "schema": SCHEMA,
            "fields": FIELDS,
            "allowed": ["in", "rd"],
            "fixtures": [fixtures[i] for i in order],
            "identifier_patterns": {"asset_id": IDENTIFIER},
            "matched_intent": True,
            "target_ids": target_ids,
            "reference": reference,
            "source_rows": {fixtures[i]["id"]: group["sources"][field]
                            for i, field in enumerate(TASK_FIELDS)},
            "ambiguous_target_ids": [fixtures[i]["id"] for i in match_indexes]
                                    if variant == "ambiguous_target" else [],
        }


def eligible_groups(prior_inputs, candidates):
    previous = [group for path in prior_inputs for group in read_json(path)]
    used_ids = {group["id"] for group in previous}
    used_text = {tokens(group[field]) for group in previous for field in TASK_FIELDS}
    selected = []
    exclusions = Counter()
    for group in read_json(candidates):
        descriptions = {tokens(group[field]) for field in TASK_FIELDS}
        if group["id"] in used_ids or len(descriptions) != len(TASK_FIELDS) or descriptions & used_text:
            exclusions["reused_description_or_group"] += 1
            continue
        cue_set = cues(group)
        if cue_set is None:
            exclusions["no_discriminating_phrase_with_shared_term"] += 1
            continue
        selected.append((group, cue_set))
        used_text.update(descriptions)
    return selected, exclusions


def generate(out, seed, development_fraction):
    candidates = SOURCE / "candidates-held-out.json"
    groups, exclusions = eligible_groups(PRIOR_INPUTS, candidates)
    by_company = defaultdict(list)
    for group, cue_set in groups:
        by_company[group["family"]].append((group, cue_set))
    if len(by_company) != 3 or any(len(group) < 2 for group in by_company.values()):
        raise ValueError("Both splits require work-order groups from all three companies")
    cases = []
    group_counts = {}
    for company, items in sorted(by_company.items()):
        random.Random(int(digest([seed, company]), 16)).shuffle(items)
        cutoff = max(1, min(len(items) - 1, round(development_fraction * len(items))))
        group_counts[company] = {"development": cutoff, "evaluation": len(items) - cutoff}
        for index, (group, cue_set) in enumerate(items):
            split = "development" if index < cutoff else "evaluation"
            cases.extend(make_cases(group, cue_set, split, seed))
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Generated duplicate request IDs")
    out.mkdir(parents=True, exist_ok=False)
    case_file = out / "cases.jsonl"
    write_rows(case_file, cases)
    write_json(out / "manifest.json", {
        "format": "augmented-maintnorm-v1",
        "source_manifest_sha256": file_hash(SOURCE / "source-manifest.json"),
        "source_candidates_sha256": file_hash(candidates),
        "prior_inputs_sha256": {path.parent.name: file_hash(path) for path in PRIOR_INPUTS},
        "generator_sha256": file_hash(Path(__file__)),
        "cases_sha256": file_hash(case_file),
        "seed": seed,
        "development_fraction": development_fraction,
        "groups_by_company_and_split": group_counts,
        "cases_by_split": dict(Counter(case["split"] for case in cases)),
        "expected_operations_by_variant": {name: op for name, (op, _) in PATTERNS.items()},
        "excluded_candidate_groups": dict(exclusions),
        "construction": "Controlled templates and reference outcomes over released de-identified work-order text.",
    })
    print(f"Generated {len(cases):,} requests from {len(groups):,} disjoint work-order groups in {out}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "data")
    parser.add_argument("--seed", type=int, default=20261121)
    parser.add_argument("--development-fraction", type=float, default=0.2)
    args = parser.parse_args()
    if not 0 < args.development_fraction < 1:
        parser.error("Development fraction must be strictly between 0 and 1")
    generate(args.out, args.seed, args.development_fraction)
