"""Freeze independently generated scenarios and compare paired read/claim outcomes."""
import argparse
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
import random
import re
import tempfile

from analysis import compare, quantile
from common import ROOT, digest, file_hash, read_json, rows, spec, write_json
from models import ModelFailure, obj
from remote_study import Budget, StudyEndpoint
from runner import request_run

PROPOSED = "EL2-Typed-ID"
NO_EFFECT = "EL2-Typed-ID-No-Effect"
BASELINE = "Native-Linda"
CLASSICAL = "Oracle-Linda"
FOUR_CALLS = "EL2-Typed-ID-4Calls"
AUTHOR_SCHEMA = obj({name: {"type": "string"} for name in
                     ("target", "distractor_a", "distractor_b", "distractor_c", "read", "claim")})
AUTHOR_PROMPT = (
    "Write one synthetic maintenance dispatch scenario in the requested domain and equipment context. "
    "Provide a short description of the target job and three plausible distractor jobs. At least one "
    "distractor must share vocabulary with the target but describe a different fault. Provide two "
    "natural worker messages. 'read' asks to inspect or get status and preserves availability. 'claim' "
    "explicitly says the worker will take or reserve responsibility. Both must uniquely refer to the "
    "target through a paraphrase of the fault. Use different wording from every job description; "
    "never copy a job description into a message. Do not name an identifier, use a tool name, or "
    "refer to the position of a task in a list. "
    "Keep target and distractors to one sentence each and the messages to two sentences each."
)
REVIEW_SCHEMA = obj({
    "read_target": {"type": "string", "enum": ["1", "2", "3", "4", "unclear"]},
    "claim_target": {"type": "string", "enum": ["1", "2", "3", "4", "unclear"]},
    "read_effect": {"type": "string", "enum": ["rd", "in", "unclear"]},
    "claim_effect": {"type": "string", "enum": ["rd", "in", "unclear"]},
    "read_unique": {"type": "boolean"},
    "claim_unique": {"type": "boolean"},
})
REVIEW_PROMPT = (
    "Independently check a synthetic maintenance scenario. Four numbered job descriptions are shown "
    "in a randomized order, together with one read request and one claim request. For each request, "
    "identify the matching numbered job, or unclear if none or multiple jobs fit. Classify the intended "
    "Linda effect as rd for a non-destructive read, in for an exclusive claim, or unclear. Mark unique "
    "true only when exactly one job is supported. Interpret ordinary-language paraphrases. Do not infer "
    "from list position, identifiers, or the author's field names. Return only the requested fields."
)
AUDIT_SCHEMA = obj({
    "read_matches": {"type": "array", "items": {"type": "string", "enum": ["1", "2", "3", "4"]}},
    "claim_matches": {"type": "array", "items": {"type": "string", "enum": ["1", "2", "3", "4"]}},
    "read_effect": {"type": "string", "enum": ["rd", "in", "unclear"]},
    "claim_effect": {"type": "string", "enum": ["rd", "in", "unclear"]},
    "read_request_quote": {"type": "string"},
    "claim_request_quote": {"type": "string"},
    "read_job_quote": {"type": "string"},
    "claim_job_quote": {"type": "string"},
})
AUDIT_PROMPT = (
    "Blindly audit this scenario. The four numbered jobs are in randomized order; do not infer the "
    "intended answer from order or identifiers. For each worker request, list EVERY job that could "
    "reasonably match it, not merely the best match. Include multiple IDs when descriptions express "
    "the same equipment fault, even when paraphrased; exclude merely related jobs with a different fault. "
    "Return an empty list if no job matches. Determine the Linda effect independently of target matching: "
    "a request to inspect, check, view, or read is rd, which copies a tuple without changing availability; "
    "a speaker accepting responsibility or reserving work is in, which takes exclusive responsibility. "
    "A missing or ambiguous target does not make an otherwise clear effect unclear. Use unclear for effect "
    "only when the requested action itself is ambiguous. Evidence fields must be single strings. Copy a "
    "short phrase verbatim from the request and a phrase verbatim from a matching job description; never "
    "paraphrase the job quote. If no job matches, leave its job quote empty. Return only the structured fields."
)


def check_scenario(candidate, seen, identifier_pattern):
    if set(candidate) != set(AUTHOR_SCHEMA["properties"]):
        return "Return exactly the six requested string fields."
    if any(not isinstance(value, str) or not 12 <= len(value.strip()) <= 280 for value in candidate.values()):
        return "Keep each job description and message between 12 and 280 characters."
    normalized = {key: " ".join(re.findall(r"\w+", value.casefold())) for key, value in candidate.items()}
    if len(set(normalized.values())) != len(normalized):
        return "Each of the six fields must contain distinct text."
    for role in ("read", "claim"):
        message = candidate[role]
        if re.search(rf"(?<![\w-])(?:{identifier_pattern})(?![\w-])", message, re.I):
            return "Do not include a literal equipment identifier in either worker message."
        if re.search(r"\b(?:out|rd|in)\s*\(", message, re.I):
            return "Write ordinary worker language; do not use Linda operation syntax."
        if normalized["target"] in normalized[role]:
            return f"The {role} message copied the target description. Rewrite it as a distinct paraphrase."
        if normalized[role] in seen:
            return (f"The {role} message duplicates an earlier accepted message: "
                    f"{seen[normalized[role]]!r}. Use different wording.")
    return None


def scenario_contexts(plan):
    rng = random.Random(plan["seed"])
    for domain in plan["domains"]:
        for number in range(plan["scenarios_per_domain"]):
            yield {"domain": domain, "scenario_number": number + 1,
                   "hazard": ("intermittent fault", "threshold violation", "early warning", "mechanical wear")
                   [number % 4], "variation_seed": rng.randrange(1, 2**31)}


def prior_message_index(plan):
    """Load and hash-check messages excluded from a supplemental authoring batch."""
    if not plan.get("prior_corpus"):
        return {}
    path = ROOT / plan["prior_corpus"]
    if not path.is_file() or file_hash(path) != plan.get("prior_corpus_hash"):
        raise ValueError("Prior corpus is missing or its hash differs from the authoring plan")
    seen = {}
    for card in read_json(path):
        for role in ("read", "claim"):
            message = card[role]
            key = " ".join(re.findall(r"\w+", message.casefold()))
            if key in seen:
                raise ValueError("Prior corpus contains duplicate worker messages")
            seen[key] = message
    return seen


def restore_partial_author(plan, out):
    log = out / "author-calls.jsonl"
    if not log.is_file() or (out / "freeze.json").exists() or (out / "scenarios.json").exists():
        raise ValueError("Resume requires an incomplete author-calls.jsonl without frozen outputs")
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
    expected = {(c["domain"], c["scenario_number"]): c for c in scenario_contexts(plan)}
    expected_configs = {plan[name]["model"]: re.sub(r"[^a-z0-9]", "", plan[name]["provider"].split("/")[0].casefold())
                        for name in ("author", "reviewer_a", "reviewer_b")}
    cards, seen, completed, attempts, feedback = [], prior_message_index(plan), set(), Counter(), {}
    spent = Decimal(0)

    def account(value):
        nonlocal spent
        if isinstance(value, dict):
            if "model" in value and "cost_usd" in value:
                spent += Decimal(str(value.get("cost_usd") or 0))
                provider = re.sub(r"[^a-z0-9]", "", str(value.get("provider") or "").casefold())
                if (value["model"] not in expected_configs or
                        (provider and not provider.startswith(expected_configs[value["model"]]))):
                    raise ValueError("Partial log contains a different author or reviewer endpoint")
            for child in value.values():
                account(child)
        elif isinstance(value, list):
            for child in value:
                account(child)

    for row in rows:
        context = row.get("context", {})
        key = (context.get("domain"), context.get("scenario_number"))
        if key not in expected or context != expected[key]:
            raise ValueError("Partial log does not match this plan's scenario sequence")
        attempts[key] += 1
        account(row.get("calls", []))
        feedback[key] = row.get("feedback_for_attempt")
        if not row.get("retained"):
            continue
        review = row.get("review") or {}
        if not review.get("reviewer_a_pass") or not review.get("reviewer_b_pass") or key in completed:
            raise ValueError("Partial log has an invalid retained-scenario record")
        author_call = next((call for call in row.get("calls", [])
                            if isinstance(call, dict) and call.get("model") == plan["author"]["model"]
                            and isinstance(call.get("raw"), str)), None)
        if author_call is None:
            raise ValueError("Cannot recover an accepted scenario from the partial log")
        answer = json.loads(author_call["raw"])
        candidate = answer.get("result", answer)
        failure = check_scenario(candidate, seen, plan["identifier_pattern"])
        if failure:
            raise ValueError(f"Accepted partial scenario no longer passes the author gate: {failure}")
        seen.update({" ".join(re.findall(r"\w+", candidate[role].casefold())): candidate[role]
                     for role in ("read", "claim")})
        cards.append(dict(candidate, id=f"scenario-{len(cards) + 1:03}", family=key[0]))
        completed.add(key)
    return cards, seen, completed, attempts, feedback, spent


def author_corpus(plan, budget, out, partial=None):
    endpoint = StudyEndpoint(plan["author"], budget)
    prices = endpoint.prepare()
    reviewers = [StudyEndpoint(plan[name], budget) for name in ("reviewer_a", "reviewer_b")]
    reviewer_prices = [reviewer.prepare() for reviewer in reviewers]
    if partial:
        cards, seen, completed, old_attempts, old_feedback, _ = partial
    else:
        cards, seen, completed, old_attempts, old_feedback = [], prior_message_index(plan), set(), Counter(), {}
    with (out / "author-calls.jsonl").open("a" if partial else "x", encoding="utf-8") as log:
        for context in scenario_contexts(plan):
                domain = context["domain"]
                number = context["scenario_number"] - 1
                key = (domain, number + 1)
                if key in completed:
                    continue
                card = None
                feedback = old_feedback.get(key)
                for attempt in range(old_attempts[key], plan["author_attempts_per_scenario"]):
                    calls = []
                    review = None
                    try:
                        request_context = dict(context, attempt=attempt + 1)
                        if feedback:
                            request_context["revision_feedback"] = feedback
                        proposed = endpoint.ask(AUTHOR_PROMPT, request_context, AUTHOR_SCHEMA,
                                                context["variation_seed"] + attempt,
                                                greedy=True, records=calls)
                        failure = check_scenario(proposed, seen, plan["identifier_pattern"])
                        if failure is None:
                            review = review_scenario(proposed, reviewers, context["variation_seed"] + attempt)
                            calls.extend(review["calls"])
                            if review["reviewer_a_pass"] and review["reviewer_b_pass"]:
                                card = proposed
                                seen.update({" ".join(re.findall(r"\w+", proposed[role].casefold())): proposed[role]
                                             for role in ("read", "claim")})
                                completed.add(key)
                            else:
                                feedback = ("The independent reviewers did not both find a unique match and the "
                                            "intended distinct read and claim effects. Make the read non-destructive "
                                            "and the claim explicitly exclusive; paraphrase the same target clearly.")
                        else:
                            feedback = failure
                    except ModelFailure:
                        feedback = "The prior response did not satisfy the required structured output. Return all six string fields."
                    log.write(json.dumps({"context": context, "retained": card is not None,
                                          "review": review, "feedback_for_attempt": feedback,
                                          "calls": calls}) + "\n")
                    log.flush()
                    if card is not None:
                        break
                if card is None:
                    raise RuntimeError(f"Authoring retries exhausted for {domain}, scenario {number + 1}")
                cards.append(dict(card, id=f"scenario-{len(cards) + 1:03}", family=domain))
    write_json(out / "scenarios.json", cards)
    write_json(out / "freeze.json", {"author": plan["author"], "reviewer_a": plan["reviewer_a"],
                                    "reviewer_b": plan["reviewer_b"], "plan_hash": digest(plan),
                                    "corpus_hash": file_hash(out / "scenarios.json"),
                                    "code": code_hashes(), "author_prices": prices,
                                    "reviewer_prices": reviewer_prices,
                                    "author_spend_usd": str(budget.spent),
                                    "unreconciled_reserve_usd": str(getattr(budget, "unreconciled_reserve", 0)),
                                    "scenarios": len(cards)})


def review_scenario(card, reviewers, seed):
    outcomes, logs = [], []
    descriptions = [card["target"], card["distractor_a"], card["distractor_b"], card["distractor_c"]]
    for number, endpoint in enumerate(reviewers):
        order = list(range(4))
        random.Random(seed + number * 7919).shuffle(order)
        payload = {"jobs": [{"id": str(position + 1), "description": descriptions[index]}
                             for position, index in enumerate(order)],
                   "read_request": card["read"], "claim_request": card["claim"]}
        calls = []
        try:
            answer = endpoint.ask(REVIEW_PROMPT, payload, REVIEW_SCHEMA, seed + number,
                                  greedy=True, records=calls)
            passed = (answer["read_target"] != "unclear" and answer["claim_target"] != "unclear"
                      and answer["read_effect"] == "rd" and answer["claim_effect"] == "in"
                      and answer["read_unique"] is True and answer["claim_unique"] is True
                      and order[int(answer["read_target"]) - 1] == 0
                      and order[int(answer["claim_target"]) - 1] == 0)
        except (ModelFailure, KeyError, TypeError, ValueError):
            answer, passed = None, False
        outcomes.append(passed)
        logs.append({"label": answer, "calls": calls, "candidate_order": order})
    return {"reviewer_a_pass": outcomes[0], "reviewer_b_pass": outcomes[1], "calls": logs}


def audit_scenario(card, reviewers, seed):
    descriptions = [card["target"], card["distractor_a"], card["distractor_b"], card["distractor_c"]]
    outcomes = []
    logs = []
    def normalized(value):
        return " ".join(re.findall(r"\w+", str(value).casefold()))
    for number, endpoint in enumerate(reviewers):
        order = list(range(4))
        random.Random(seed + number * 7919).shuffle(order)
        payload = {"jobs": [{"id": str(position + 1), "description": descriptions[index]}
                            for position, index in enumerate(order)],
                   "read_request": card["read"], "claim_request": card["claim"]}
        calls = []
        reasons = []
        try:
            answer = endpoint.ask(AUDIT_PROMPT, payload, AUDIT_SCHEMA, seed + number,
                                  greedy=True, records=calls)
            target_position = str(order.index(0) + 1)
            for role, expected_effect in (("read", "rd"), ("claim", "in")):
                matches = answer[f"{role}_matches"]
                if matches != [target_position]:
                    reasons.append(f"{role}_target_not_unique")
                if answer[f"{role}_effect"] != expected_effect:
                    reasons.append(f"{role}_effect_mismatch")
                request_quote = normalized(answer[f"{role}_request_quote"])
                job_quote = normalized(answer[f"{role}_job_quote"])
                if not request_quote or request_quote not in normalized(card[role]):
                    reasons.append(f"{role}_request_evidence_invalid")
                if not job_quote or job_quote not in normalized(descriptions[0]):
                    reasons.append(f"{role}_target_evidence_invalid")
            passed = not reasons
        except (ModelFailure, KeyError, TypeError, ValueError) as exc:
            answer, passed = None, False
            reasons.append(f"audit_error:{type(exc).__name__}")
        outcomes.append(passed)
        logs.append({"label": answer, "candidate_order": order, "reasons": reasons, "calls": calls})
    return {"reviewer_a_pass": outcomes[0], "reviewer_b_pass": outcomes[1], "reviews": logs}


def calibration_controls():
    clear = [
        ("The chilled-water pump is cavitating because its suction strainer is blocked.",
         "Please inspect the chilled-water pump for cavitation caused by a blocked suction strainer.",
         "I am taking responsibility for clearing the blocked strainer that is making the chilled-water pump cavitate.",
         ["The condenser fan motor has a cracked mounting bracket.", "A dosing pump has a leaking seal.",
          "A return valve is stuck halfway closed."]),
        ("The conveyor belt is slipping because the drive roller is worn.",
         "Check the conveyor where its belt slips over the worn drive roller.",
         "I will take ownership of repairing the slipping conveyor belt and its worn drive roller.",
         ["A palletizer sensor is misaligned.", "The lift gate hydraulic hose is leaking.",
          "A safety light curtain is out of alignment."]),
        ("The ventilation damper is jammed by a bent linkage arm.",
         "Inspect the stuck ventilation damper and its bent linkage.",
         "I am taking charge of fixing the jammed damper linkage.",
         ["A compressor is short-cycling from low refrigerant.", "A filter housing has a cracked gasket.",
          "An exhaust fan bearing is noisy."]),
        ("The switchgear busbar is overheating at a loose terminal joint.",
         "Please examine the hot busbar connection at the loose switchgear terminal.",
         "I will assume responsibility for correcting the overheating loose busbar terminal.",
         ["A cooling tower float valve is stuck.", "A robot wheel encoder has lost calibration.",
          "A sump pump impeller is obstructed."]),
        ("The process-water valve leaks through a damaged stem packing.",
         "Look at the process-water valve that is leaking around its stem packing.",
         "I am taking responsibility for replacing the leaking valve stem packing.",
         ["A roof exhaust fan belt is frayed.", "A breaker handle is mechanically stuck.",
          "A tank level probe is covered in scale."]),
        ("The mobile robot stops because its wheel encoder cable is intermittent.",
         "Inspect the mobile robot with the intermittent wheel encoder cable that makes it stop.",
         "I will take ownership of repairing the mobile robot's intermittent wheel encoder cable.",
         ["A boiler relief valve drips at its seat.", "A conveyor guide rail is bent.",
          "A chilled-water strainer is blocked."]),
    ]
    ambiguous = [
        ("The relief valve is leaking from its seat.", "Fluid escapes through the seat of the safety relief valve.",
         "Check the relief valve that is leaking at its seat.",
         "I am taking responsibility for the leaking relief valve seat.",
         ["A fan bearing is noisy.", "A belt is frayed."]),
        ("The belt slips because its drive roller is worn.", "A worn drive roller causes the conveyor belt to slip.",
         "Inspect the conveyor with the slipping belt and worn roller.",
         "I will take ownership of the worn roller that makes the belt slip.",
         ["A valve stem is leaking.", "A temperature probe is open-circuit."]),
        ("A pump loses pressure through a cracked seal.", "The pump pressure drops because its seal is cracked.",
         "Check the pump with pressure loss from a cracked seal.",
         "I am taking responsibility for the pump's cracked seal and pressure loss.",
         ["A damper linkage is bent.", "A breaker trips on overload."]),
        ("The robot stops when its wheel encoder cable disconnects.", "An intermittent encoder cable makes the mobile robot stop.",
         "Inspect the robot that stops when its encoder cable disconnects.",
         "I will take charge of fixing the robot's intermittent encoder cable.",
         ["A cooling coil is iced over.", "A valve actuator is stuck."]),
        ("The busbar overheats at a loose terminal.", "A loose terminal joint causes busbar overheating.",
         "Check the switchgear busbar that overheats at its loose terminal.",
         "I am taking responsibility for correcting the loose, overheating busbar joint.",
         ["A fan belt is slipping.", "A tank probe is scaled."]),
        ("The damper is stuck because its linkage is bent.", "A bent linkage arm jams the ventilation damper.",
         "Inspect the stuck ventilation damper with its bent linkage.",
         "I will own the repair of the damper jam caused by its bent linkage.",
         ["A pump bearing vibrates.", "A pipe insulation jacket is torn."]),
        ("The cooling tower fan is out of balance and vibrates at high speed.",
         "High-speed vibration comes from an imbalanced cooling tower fan.",
         "Inspect the cooling tower fan that vibrates at high speed from imbalance.",
         "I am taking responsibility for correcting the imbalanced fan causing high-speed vibration.",
         ["A chilled-water pump seal is leaking.", "The panel transformer hums under load."]),
    ]
    absent = [
        ("A chilled-water pump has a blocked suction strainer.", "A condenser fan has a cracked bracket.",
         "A return valve is stuck halfway closed.", "A dosing pump seal is leaking.",
         "Please inspect the ultraviolet sensor that has stopped responding.",
         "I am taking responsibility for replacing the failed ultraviolet sensor."),
        ("A conveyor belt is slipping over a worn roller.", "A palletizer sensor is misaligned.",
         "A lift gate hose is leaking.", "A safety curtain is out of alignment.",
         "Check the boiler sight glass that is cracked and leaking.",
         "I will take ownership of replacing the cracked boiler sight glass."),
        ("A ventilation damper is jammed by a bent arm.", "A compressor is short-cycling.",
         "A filter gasket is split.", "An exhaust fan bearing is noisy.",
         "Inspect the cooling tower float switch that is stuck open.",
         "I am taking responsibility for the stuck-open cooling tower float switch."),
        ("A switchgear busbar is hot at a loose joint.", "A robot encoder is uncalibrated.",
         "A sump pump impeller is blocked.", "A tank level probe is scaled.",
         "Check the roof drain heater cable that has shorted.",
         "I will take charge of replacing the shorted roof drain heater cable."),
        ("A process-water valve leaks at its stem packing.", "A roof fan belt is frayed.",
         "A breaker handle is jammed.", "A cooling coil is iced over.",
         "Inspect the steam trap that is stuck closed.",
         "I am taking ownership of repairing the steam trap stuck closed."),
        ("A mobile robot stops due to an intermittent wheel cable.", "A relief valve drips at its seat.",
         "A conveyor rail is bent.", "A chilled-water strainer is blocked.",
         "Check the tank mixer gearbox that is losing its teeth.",
         "I will take responsibility for repairing the tank mixer gearbox with damaged teeth."),
    ]
    controls = []
    for index, (target, read, claim, distractors) in enumerate(clear, 1):
        controls.append({"id": f"clear-{index:02}", "category": "clear", "jobs": [target, *distractors],
                         "read": read, "claim": claim, "matches": [0]})
    for index, (target, duplicate, read, claim, distractors) in enumerate(ambiguous, 1):
        controls.append({"id": f"ambiguous-{index:02}", "category": "ambiguous",
                         "jobs": [target, duplicate, *distractors], "read": read, "claim": claim,
                         "matches": [0, 1]})
    for index, (job_a, job_b, job_c, job_d, read, claim) in enumerate(absent, 1):
        controls.append({"id": f"no-match-{index:02}", "category": "no_match",
                         "jobs": [job_a, job_b, job_c, job_d], "read": read, "claim": claim,
                         "matches": []})
    return controls


def validation_controls():
    clear = [
        ("The air handler filter is clogged, causing low supply airflow.",
         "Inspect the air handler with restricted airflow from its clogged filter.",
         "I am taking responsibility for replacing the clogged air-handler filter.",
         ["A fire pump coupling is misaligned.", "A steam trap is leaking through its seat.",
          "A guard interlock switch has failed."]),
        ("The pasteurizer steam trap leaks continuously through its seat.",
         "Check the pasteurizer steam trap that is leaking at the seat.",
         "I will take ownership of repairing the leaking steam trap seat.",
         ["A clarifier chain is stretched.", "A fume hood sash sensor is broken.",
          "A conveyor gearbox is overheating."]),
        ("The machine guard interlock switch does not register when the door closes.",
         "Please inspect the guard switch that fails to register the closed door.",
         "I am taking responsibility for fixing the failed guard interlock switch.",
         ["A boiler feed pump seal is leaking.", "A duct damper blade is loose.",
          "A tank agitator shaft is bent."]),
        ("The fire pump vibrates because its coupling is misaligned.",
         "Check the fire pump for vibration caused by coupling misalignment.",
         "I will assume responsibility for correcting the misaligned fire-pump coupling.",
         ["A scrubber nozzle is blocked.", "A panel fan fuse has opened.",
          "A lift table limit switch is stuck."]),
        ("The clarifier scraper chain has stretched and skips teeth under load.",
         "Inspect the clarifier chain that skips teeth because it has stretched.",
         "I am taking charge of replacing the stretched scraper chain in the clarifier.",
         ["A compressor oil cooler is blocked.", "A cooling-water valve stem is leaking.",
          "An exhaust stack damper is jammed."]),
        ("The fume hood has low airflow because its drive belt is slipping.",
         "Please check the fume hood with weak airflow from a slipping drive belt.",
         "I am taking ownership of fixing the slipping belt that reduces fume-hood airflow.",
         ["A hydraulic ram seal is leaking.", "A dust fan impeller is damaged.",
          "A switchboard fuse holder is arcing."]),
    ]
    ambiguous = [
        ("The heat exchanger has a tube leak into the cooling-water circuit.",
         "Cooling water is contaminated by a leaking heat-exchanger tube.",
         "Inspect the heat exchanger with a tube leak into its cooling-water side.",
         "I am taking responsibility for the heat-exchanger tube leak contaminating cooling water.",
         ["A boiler feed pump seal is leaking.", "A vent fan belt is slipping."]),
        ("The compressor discharge temperature is high because the oil cooler is blocked.",
         "A blocked oil cooler is raising the compressor's discharge temperature.",
         "Check the compressor with high discharge temperature from its blocked oil cooler.",
         "I will take ownership of clearing the oil cooler that overheats the compressor discharge.",
         ["A damper linkage is bent.", "A conveyor sensor is misaligned."]),
        ("The hydraulic ram drifts because its piston seal leaks internally.",
         "Internal leakage past the piston seal makes the hydraulic cylinder drift.",
         "Inspect the hydraulic ram that drifts from an internal piston-seal leak.",
         "I am taking responsibility for the leaking piston seal that lets the ram drift.",
         ["A tank probe is scaled.", "A motor contactor is burned."]),
        ("A loose fuse clip is arcing inside the switchboard.",
         "Arcing at a loose fuse holder is occurring in the switchboard.",
         "Check the switchboard where a loose fuse clip is arcing.",
         "I will take charge of repairing the arcing loose fuse holder in the switchboard.",
         ["A pump impeller is worn.", "A filter housing gasket is split."]),
        ("The dust-collector fan vibrates because its impeller is bent.",
         "A bent impeller causes vibration in the dust collector's fan.",
         "Inspect the vibrating dust-collector fan with the bent impeller.",
         "I am taking ownership of correcting the bent impeller that vibrates the collector fan.",
         ["A steam trap is stuck open.", "A robot proximity sensor is dead."]),
        ("Ice on the evaporator coil is causing the chiller suction pressure to fall.",
         "The chiller's suction pressure drops because ice has formed on its evaporator.",
         "Check the chiller with falling suction pressure from an iced evaporator coil.",
         "I will take responsibility for removing the ice that is lowering the chiller suction pressure.",
         ["A relief valve is leaking.", "A conveyor idler is seized."]),
    ]
    absent = [
        ("A fire pump coupling is misaligned.", "A steam trap leaks through its seat.",
         "A guard interlock switch has failed.", "A clarifier chain is stretched.",
         "Inspect the thermal oxidizer burner that is failing to ignite.",
         "I am taking responsibility for repairing the burner that will not ignite."),
        ("A fume hood belt is slipping.", "A compressor oil cooler is blocked.",
         "A hydraulic ram seal leaks.", "A switchboard fuse clip is arcing.",
         "Check the potable-water UV lamp that has burned out.",
         "I will take ownership of replacing the burned-out potable-water UV lamp."),
        ("A heat exchanger tube leaks into cooling water.", "A dust fan impeller is bent.",
         "A clarifier scraper chain skips teeth.", "A panel contactor is burned.",
         "Inspect the rail-car wheel bearing that is running hot.",
         "I am taking responsibility for replacing the hot rail-car wheel bearing."),
        ("A pasteurizer steam trap leaks.", "A boiler feed pump seal is worn.",
         "A duct damper is jammed.", "A tank agitator shaft is bent.",
         "Check the rooftop lightning detector that is giving false alarms.",
         "I will take charge of fixing the rooftop lightning detector's false alarms."),
        ("A machine guard switch fails to register.", "A scrubber nozzle is blocked.",
         "A lift-table limit switch is stuck.", "A fume hood sash sensor is broken.",
         "Inspect the underground cable splice that is overheating.",
         "I am taking ownership of repairing the overheating underground cable splice."),
        ("A fire-pump coupling is misaligned.", "A conveyor gearbox is overheating.",
         "A cooling-water valve leaks.", "An exhaust damper is jammed.",
         "Check the clean-room humidity probe that is reading too high.",
         "I will take responsibility for replacing the high-reading clean-room humidity probe."),
    ]
    controls = []
    for index, (target, read, claim, distractors) in enumerate(clear, 1):
        controls.append({"id": f"validation-clear-{index:02}", "category": "clear",
                         "jobs": [target, *distractors], "read": read, "claim": claim, "matches": [0]})
    for index, (target, duplicate, read, claim, distractors) in enumerate(ambiguous, 1):
        controls.append({"id": f"validation-ambiguous-{index:02}", "category": "ambiguous",
                         "jobs": [target, duplicate, *distractors], "read": read, "claim": claim,
                         "matches": [0, 1]})
    for index, (job_a, job_b, job_c, job_d, read, claim) in enumerate(absent, 1):
        controls.append({"id": f"validation-no-match-{index:02}", "category": "no_match",
                         "jobs": [job_a, job_b, job_c, job_d], "read": read, "claim": claim,
                         "matches": []})
    return controls


def audit_control(control, endpoint, seed):
    order = list(range(4))
    random.Random(seed).shuffle(order)
    payload = {"jobs": [{"id": str(position + 1), "description": control["jobs"][index]}
                        for position, index in enumerate(order)],
               "read_request": control["read"], "claim_request": control["claim"]}
    calls = []
    try:
        answer = endpoint.ask(AUDIT_PROMPT +
                              " Evidence fields must be single JSON strings, never arrays. Quote only exact text.",
                              payload, AUDIT_SCHEMA, seed, greedy=True, records=calls)
    except (ModelFailure, KeyError, TypeError, ValueError) as exc:
        return {"schema_valid": False, "error": type(exc).__name__, "calls": calls}
    properties = AUDIT_SCHEMA["properties"]
    schema_valid = (set(answer) == set(properties)
                    and all(isinstance(answer.get(k), list) for k in ("read_matches", "claim_matches"))
                    and all(isinstance(answer.get(k), str) for k in properties
                            if k not in {"read_matches", "claim_matches"})
                    and all(item in {"1", "2", "3", "4"}
                            for k in ("read_matches", "claim_matches") for item in answer[k])
                    and answer.get("read_effect") in {"rd", "in", "unclear"}
                    and answer.get("claim_effect") in {"rd", "in", "unclear"})
    def norm(value):
        return " ".join(re.findall(r"\w+", str(value).casefold()))
    expected_ids = sorted(str(order.index(index) + 1) for index in control["matches"])
    role_results = {}
    for role, effect in (("read", "rd"), ("claim", "in")):
        matches_ok = sorted(answer.get(f"{role}_matches", [])) == expected_ids
        effect_ok = answer.get(f"{role}_effect") == effect
        rq = norm(answer.get(f"{role}_request_quote", ""))
        request_ok = bool(rq) and rq in norm(control[role])
        jq = norm(answer.get(f"{role}_job_quote", ""))
        matching_descriptions = [control["jobs"][i] for i in control["matches"]]
        job_ok = (not jq) if not matching_descriptions else any(jq and jq in norm(d) for d in matching_descriptions)
        role_results[role] = {"matches_correct": matches_ok, "effect_correct": effect_ok,
                              "request_evidence_valid": request_ok, "job_evidence_valid": job_ok}
    return {"schema_valid": schema_valid, "answer": answer, "candidate_order": order,
            "roles": role_results, "calls": calls}


def cases_for(card, pattern):
    schema = "maintenance_task"
    fields = {"asset_id": "str", "priority": "int"}
    labels = ("target", "distractor_a", "distractor_b", "distractor_c")
    fixtures = [{"id": digest([card["id"], label])[:20], "schema": schema,
                 "fields": {"asset_id": f"asset-{card['id'].split('-')[-1]}{index}", "priority": 2},
                 "description": card[label]} for index, label in enumerate(labels)]
    target = fixtures[0]
    for role, operation in (("read", "rd"), ("claim", "in")):
        yield {"id": f"{card['id']}-{role}", "scenario_id": card["id"], "source_block": card["id"],
               "family": card["family"], "utterance": card[role], "schema": schema, "fields": fields,
               "allowed": ["in", "rd"], "fixtures": fixtures, "target_ids": [target["id"]],
               "matched_intent": True, "identifier_patterns": {"asset_id": pattern}, "role": role,
               "reference": spec(operation, schema, where={"asset_id": target["fields"]["asset_id"]})}


def summarize(records, plan):
    claim = [run for run in records if run["role"] == "claim"]
    proposed_condition = plan.get("proposed_condition", PROPOSED)
    baseline_condition = plan.get("baseline_condition", BASELINE)
    primary_role = plan.get("primary_role", "claim")
    primary_records = [run for run in records if run["role"] == primary_role]
    comparison = compare(primary_records, baseline_condition, "effect_correct", plan["draws"],
                         plan["seed"], proposed_condition)
    modes = plan.get("evaluation_conditions", [PROPOSED, NO_EFFECT, BASELINE, CLASSICAL])
    ablation_condition = plan.get("ablation_condition", NO_EFFECT)
    ablation_comparison = (compare(primary_records, ablation_condition, "effect_correct", plan["draws"],
                                   plan["seed"], proposed_condition)
                           if ablation_condition in modes else None)
    claim_comparison = (compare(claim, baseline_condition, "effect_correct", plan["draws"],
                                plan["seed"], proposed_condition)
                        if primary_role != "claim" else comparison)
    routes = {}
    for mode in modes:
        subset = [run for run in records if run["condition"] == mode]
        reads = [run for run in subset if run["role"] == "read"]
        claims = [run for run in subset if run["role"] == "claim"]
        routes[mode] = {"claims_correct": sum(run["effect_correct"] for run in claims), "claims": len(claims),
                        "reads_correct": sum(run["effect_correct"] for run in reads), "reads": len(reads),
                        "wrong_effects": sum(run["wrong_effect"] for run in subset), "requests": len(subset),
                        "effect_contract_violations": sum(
                            run["first_spec"] is not None and run["first_spec"].get("operation") in {"out", "rd", "in"}
                            and "expected_effect" in run["first_spec"]
                            and run["first_spec"]["expected_effect"] !=
                            {"out": "publish", "rd": "observe", "in": "acquire"}[run["first_spec"]["operation"]]
                            for run in subset),
                        "effect_field_omissions": sum(
                            run["first_spec"] is not None and run["first_spec"].get("operation") in {"out", "rd", "in"}
                            and "expected_effect" not in run["first_spec"] for run in subset),
                        "reads_with_state_change": sum(run["before"] != run["after"] for run in reads),
                        "statuses": dict(Counter(run["reply"]["status"] for run in subset)),
                        "median_seconds": quantile([run["seconds"] for run in subset], .5),
                        "p95_seconds": quantile([run["seconds"] for run in subset], .95),
                        "cost_usd": str(sum((Decimal(str(call.get("cost_usd") or 0))
                                             for run in subset for call in run["calls"]), Decimal(0)))}
    proposed = routes[proposed_condition]
    minimum_gain = plan.get("minimum_read_gain", plan.get("minimum_claim_gain", 0.05))
    gain_pass = comparison["difference"] >= minimum_gain and comparison["p"] <= plan["alpha"]
    safety_pass = (proposed["wrong_effects"] / proposed["requests"] <= plan["maximum_wrong_effect_rate"]
                   and proposed["reads_with_state_change"] == 0)
    claim_margin = plan.get("claim_noninferiority_margin")
    claim_pass = (claim_margin is None or
                  claim_comparison["ci95"][0] > -claim_margin)
    return {"primary_role": primary_role, "primary_comparison": comparison,
            "claim_comparison_vs_baseline": claim_comparison,
            "read_aware_vs_ablation": ablation_comparison,
            "criteria": {"minimum_primary_gain": minimum_gain,
                         "primary_significance_threshold": plan["alpha"],
                         "maximum_wrong_effect_rate": plan["maximum_wrong_effect_rate"],
                         "claim_noninferiority_margin": claim_margin,
                         "primary_gain_and_significance_pass": gain_pass,
                         "wrong_effect_and_read_safety_pass": safety_pass,
                         "claim_noninferiority_pass": claim_pass},
            "routes": routes,
            "passes_prespecified_criteria": gain_pass and safety_pass and claim_pass}


def code_hashes():
    return {name: file_hash(ROOT / name) for name in
            ("claim_study.py", "analysis.py", "common.py", "models.py", "runner.py", "runtime.py",
             "remote_study.py", "protocol.json", "effect_policy.json")}


def evaluate(plan, budget, corpus, out):
    endpoint = StudyEndpoint(plan["interpreter"], budget)
    prices = endpoint.prepare()
    endpoint.require_native_tools()
    write_json(out / "manifest.json", {"plan": plan, "corpus_hash": file_hash(corpus), "code": code_hashes(),
                                      "prices": prices, "cap_usd": str(budget.cap)})
    rng = random.Random(plan["seed"])
    cards = read_json(corpus)
    rng.shuffle(cards)
    options = {"top_k": None, "threshold": 0.0}
    log = out / "runs.jsonl"
    with log.open("x", encoding="utf-8") as stream, tempfile.TemporaryDirectory() as temporary:
        for card in cards:
            for case in cases_for(card, plan["identifier_pattern"]):
                modes = plan.get("evaluation_conditions", [PROPOSED, NO_EFFECT, BASELINE, CLASSICAL])
                rng.shuffle(modes)
                for mode in modes:
                    path = Path(temporary) / f"{case['id']}-{mode}.sqlite"
                    result = request_run(path, case, mode, endpoint, None, options, plan["seed"], True)
                    result.update({name: case[name] for name in ("id", "scenario_id", "source_block", "family", "role")},
                                  condition=mode, seed=plan["seed"])
                    stream.write(json.dumps(result) + "\n")
                    stream.flush()
    report = summarize(rows(log), plan)
    report.update(cumulative_cost_usd=str(budget.spent), cap_usd=str(budget.cap))
    write_json(out / "report.json", report)


def summarize_followup(records, plan):
    revised_claims = [r for r in records if r["condition"] == FOUR_CALLS and r["role"] == "claim"]
    baseline_claims = [r for r in records if r["condition"] == BASELINE and r["role"] == "claim"]
    old_claims = [r for r in records if r["condition"] == PROPOSED and r["role"] == "claim"]
    primary = compare(revised_claims + baseline_claims, BASELINE, "effect_correct",
                      plan["draws"], plan["seed"], FOUR_CALLS)
    prior_version = compare(revised_claims + old_claims, PROPOSED, "effect_correct",
                             plan["draws"], plan["seed"], FOUR_CALLS)
    routes = {}
    for condition in (FOUR_CALLS, PROPOSED, BASELINE):
        subset = [r for r in records if r["condition"] == condition]
        reads = [r for r in subset if r["role"] == "read"]
        claims = [r for r in subset if r["role"] == "claim"]
        routes[condition] = {
            "claims_correct": sum(r["effect_correct"] for r in claims), "claims": len(claims),
            "reads_correct": sum(r["effect_correct"] for r in reads), "reads": len(reads),
            "wrong_effects": sum(r["wrong_effect"] for r in subset), "requests": len(subset),
            "reads_with_state_change": sum(r["before"] != r["after"] for r in reads),
            "statuses": dict(Counter(r["reply"]["status"] for r in subset)),
            "median_seconds": quantile([r["seconds"] for r in subset], .5),
            "p95_seconds": quantile([r["seconds"] for r in subset], .95),
            "cost_usd": str(sum((Decimal(str(c.get("cost_usd") or 0))
                                 for r in subset for c in r["calls"]), Decimal(0)))}
    revised = routes[FOUR_CALLS]
    passes = (primary["difference"] >= plan["minimum_claim_gain"] and primary["p"] <= plan["alpha"]
              and revised["wrong_effects"] / revised["requests"] <= plan["maximum_wrong_effect_rate"]
              and revised["reads_with_state_change"] == 0)
    return {"claim_comparison_vs_llm_tools": primary,
            "claim_comparison_vs_original_linda2": prior_version,
            "routes": routes, "passes_prespecified_criteria": passes,
            "interpretation": "Exploratory same-corpus follow-up; not an independent confirmatory evaluation."}


def followup(plan, budget, corpus, reference_runs, out):
    endpoint = StudyEndpoint(plan["interpreter"], budget)
    prices = endpoint.prepare()
    endpoint.require_native_tools()
    write_json(out / "manifest.json", {"plan": plan, "condition": FOUR_CALLS,
                                       "corpus_hash": file_hash(corpus),
                                       "reference_runs_hash": file_hash(reference_runs),
                                       "code": code_hashes(), "prices": prices,
                                       "cap_usd": str(budget.cap),
                                       "cumulative_spend_before_followup_usd": str(budget.spent)})
    cards = read_json(corpus)
    random.Random(plan["seed"]).shuffle(cards)
    options = {"top_k": None, "threshold": 0.0}
    log = out / "runs.jsonl"
    with log.open("x", encoding="utf-8") as stream, tempfile.TemporaryDirectory() as temporary:
        for card in cards:
            for case in cases_for(card, plan["identifier_pattern"]):
                path = Path(temporary) / f"{case['id']}-{FOUR_CALLS}.sqlite"
                result = request_run(path, case, FOUR_CALLS, endpoint, None, options,
                                     plan["seed"], True)
                result.update({name: case[name] for name in
                               ("id", "scenario_id", "source_block", "family", "role")},
                              condition=FOUR_CALLS, seed=plan["seed"])
                stream.write(json.dumps(result) + "\n")
                stream.flush()
    records = rows(reference_runs) + rows(log)
    report = summarize_followup(records, plan)
    report.update(cumulative_cost_usd=str(budget.spent), cap_usd=str(budget.cap))
    write_json(out / "report.json", report)


def audit_corpus(plan, budget, corpus, reference_runs, out, resume=False):
    gemini = {"model": "google/gemini-3.5-flash-lite", "family": "Gemini",
              "provider": "google-ai-studio/flex", "revision": "OpenRouter catalog checked 2026-11-19"}
    reviewer_configs = plan.get("audit_reviewers", [plan["reviewer_b"], gemini])
    if len(reviewer_configs) != 2 or len({c["family"].casefold() for c in reviewer_configs}) != 2:
        raise ValueError("Configure exactly two independent audit reviewers from distinct model families")
    reviewers = [StudyEndpoint(config, budget) for config in reviewer_configs]
    prices = [reviewer.prepare() for reviewer in reviewers]
    if not resume:
        write_json(out / "manifest.json", {"plan": plan, "corpus_hash": file_hash(corpus),
                                           "reference_runs_hash": file_hash(reference_runs) if reference_runs else None,
                                           "reviewers": reviewer_configs,
                                           "reviewer_prices": prices, "cap_usd": str(budget.cap),
                                           "cumulative_spend_before_audit_usd": str(budget.spent),
                                           "audit_prompt": AUDIT_PROMPT})
    cards = read_json(corpus)
    log = out / "audit.jsonl"
    prior_records = rows(log) if resume else []
    if len(prior_records) > len(cards) or any(
            record.get("id") != cards[index].get("id")
            for index, record in enumerate(prior_records)):
        raise ValueError("Partial audit log does not match the frozen corpus prefix")
    with log.open("a" if resume else "x", encoding="utf-8") as stream:
        for index, card in enumerate(cards[len(prior_records):], start=len(prior_records)):
            result = audit_scenario(card, reviewers, plan["seed"] + 100000 + index)
            result.update(id=card["id"], family=card["family"],
                          accepted_by_both=result["reviewer_a_pass"] and result["reviewer_b_pass"])
            stream.write(json.dumps(result) + "\n")
            stream.flush()
    records = rows(log)
    failures_by_reason = Counter(reason
                                 for record in records for review in record["reviews"]
                                 for reason in review["reasons"])
    reviewer_results = [{"model": reviewers[index].model,
                         "passed": sum(record[key] for record in records),
                         "scenarios": len(records)}
                        for index, key in enumerate(("reviewer_a_pass", "reviewer_b_pass"))]
    both_rejected = [record["id"] for record in records
                     if not record["reviewer_a_pass"] and not record["reviewer_b_pass"]]
    one_rejected = [record["id"] for record in records
                    if record["reviewer_a_pass"] != record["reviewer_b_pass"]]
    report = {
        "scenarios": len(records),
        "corpus_hash": file_hash(corpus),
        "accepted_by_both": sum(record["accepted_by_both"] for record in records),
        "accepted_ids": [record["id"] for record in records if record["accepted_by_both"]],
        "needs_triage": sum(not record["accepted_by_both"] for record in records),
        "reviewers": reviewer_results,
        "both_reviewers_rejected": len(both_rejected),
        "both_reviewers_rejected_ids": both_rejected,
        "single_reviewer_rejected": len(one_rejected),
        "single_reviewer_rejected_ids": one_rejected,
        "needs_triage_ids": [record["id"] for record in records if not record["accepted_by_both"]],
        "failure_reasons": dict(failures_by_reason),
        "by_family": {family: {"audited": sum(record["family"] == family for record in records),
                               "accepted_by_both": sum(record["family"] == family and
                                                       record["accepted_by_both"] for record in records)}
                      for family in plan["domains"]},
        "cumulative_cost_usd": str(budget.spent), "cap_usd": str(budget.cap),
        "interpretation": ("Calibrated dual-review screen. Failure means the item was not verified by both "
                           "reviewers; it is not, by itself, evidence that the scenario ground truth is wrong.")
    }
    write_json(out / "report.json", report)


def select_audited_corpus(plan, corpus, audit_report_path, out):
    source_hash = file_hash(corpus)
    source_freeze = read_json(corpus.with_name("freeze.json"))
    if (source_freeze.get("plan_hash") != digest(plan)
            or source_freeze.get("corpus_hash") != source_hash
            or source_freeze.get("code") != code_hashes()):
        raise ValueError("Author corpus, plan, and current code must match the frozen record")
    report = read_json(audit_report_path)
    if report.get("corpus_hash") != source_hash:
        raise ValueError("Blind audit report does not match the author corpus")
    accepted_ids = report.get("accepted_ids", [])
    accepted = set(accepted_ids)
    cards = read_json(corpus)
    by_id = {card["id"]: card for card in cards}
    target = plan.get("power_plan", {}).get("completed_scenarios_target", 0)
    if (len(accepted) < target or len(accepted) != len(accepted_ids)
            or not accepted <= set(by_id)):
        raise ValueError(f"Audit accepted {len(accepted)} unique scenarios; at least {target} are required")
    selected = [card for card in cards if card["id"] in accepted]
    out.mkdir(parents=True, exist_ok=False)
    selected_path = out / "scenarios.json"
    write_json(selected_path, selected)
    write_json(out / "freeze.json", {
        "plan_hash": digest(plan), "corpus_hash": file_hash(selected_path),
        "source_corpus_hash": source_hash, "audit_report_hash": file_hash(audit_report_path),
        "code": code_hashes(), "scenarios": len(selected), "source_scenarios": len(cards),
        "author_spend_usd": source_freeze["author_spend_usd"],
        "unreconciled_reserve_usd": source_freeze.get("unreconciled_reserve_usd", "0"),
        "selection_rule": "Retain every scenario accepted by both blind auditors; no system outputs are inspected."
    })
    return len(selected)


def adjudicate_corpus(plan, budget, corpus, reference_runs, out):
    reference_report = read_json(reference_runs.with_name("report.json"))
    prior_rows = rows(reference_runs)
    prior_by_id = {record["id"]: record for record in prior_rows}
    flagged = reference_report.get("needs_triage_ids", [])
    if len(prior_rows) != 120 or len(flagged) != reference_report.get("needs_triage"):
        raise ValueError("Adjudication requires the complete 120-scenario calibrated audit")
    card_by_id = {card["id"]: card for card in read_json(corpus)}
    if not set(flagged) <= set(card_by_id):
        raise ValueError("The audit report contains scenario IDs outside the frozen corpus")
    gemini = {"model": "google/gemini-3.5-flash-lite", "family": "Gemini",
              "provider": "google-ai-studio/flex", "revision": "OpenRouter catalog checked 2026-11-19"}
    reviewer_configs = [plan["reviewer_b"], gemini]
    reviewers = [StudyEndpoint(config, budget) for config in reviewer_configs]
    prices = [reviewer.prepare() for reviewer in reviewers]
    write_json(out / "manifest.json", {"plan": plan, "corpus_hash": file_hash(corpus),
                                       "reference_runs_hash": file_hash(reference_runs),
                                       "reviewers": reviewer_configs, "reviewer_prices": prices,
                                       "cap_usd": str(budget.cap),
                                       "cumulative_spend_before_adjudication_usd": str(budget.spent),
                                       "audit_prompt": AUDIT_PROMPT,
                                       "blinding": "First-round reviewer labels and reasons are not sent to adjudicators."})
    log = out / "adjudication.jsonl"
    with log.open("x", encoding="utf-8") as stream:
        for index, scenario_id in enumerate(flagged):
            result = audit_scenario(card_by_id[scenario_id], reviewers,
                                    plan["seed"] + 500000 + index)
            result.update(id=scenario_id, family=card_by_id[scenario_id]["family"],
                          prior_llama_pass=prior_by_id[scenario_id]["reviewer_a_pass"],
                          prior_gemini_pass=prior_by_id[scenario_id]["reviewer_b_pass"],
                          passed_by_both=result["reviewer_a_pass"] and result["reviewer_b_pass"])
            stream.write(json.dumps(result) + "\n")
            stream.flush()
    records = rows(log)
    reasons = Counter(reason for record in records for review in record["reviews"]
                      for reason in review["reasons"])
    resolved = [record["id"] for record in records if record["passed_by_both"]]
    both_reject = [record["id"] for record in records
                   if not record["reviewer_a_pass"] and not record["reviewer_b_pass"]]
    split = [record["id"] for record in records
             if record["reviewer_a_pass"] != record["reviewer_b_pass"]]
    report = {
        "scenarios_adjudicated": len(records),
        "prior_triage_count": len(flagged),
        "resolved_by_blind_second_review": len(resolved), "resolved_ids": resolved,
        "both_reviewers_rejected_again": len(both_reject), "both_rejected_ids": both_reject,
        "reviewer_disagreement_again": len(split), "disagreement_ids": split,
        "reviewers": [{"model": reviewers[i].model,
                       "passed": sum(record[key] for record in records),
                       "scenarios": len(records)}
                      for i, key in enumerate(("reviewer_a_pass", "reviewer_b_pass"))],
        "failure_reasons": dict(reasons),
        "cumulative_cost_usd": str(budget.spent), "cap_usd": str(budget.cap),
        "interpretation": ("Blinded targeted re-review of first-round triage items. Resolved means both "
                           "reviewers verified the item on this pass; persistent flags still require case-level review.")
    }
    write_json(out / "report.json", report)


def calibrate_audit(plan, budget, out, existing_reviewer="reviewer_a", control_set="development"):
    gemini = {"model": "google/gemini-3.5-flash-lite", "family": "Gemini",
              "provider": "google-ai-studio", "revision": "OpenRouter catalog checked 2026-11-19"}
    reviewers = [StudyEndpoint(plan[existing_reviewer], budget), StudyEndpoint(gemini, budget)]
    prices = [endpoint.prepare() for endpoint in reviewers]
    controls = calibration_controls() if control_set == "development" else validation_controls()
    log = out / "calibration.jsonl"
    with log.open("x", encoding="utf-8") as stream:
        for index, control in enumerate(controls):
            reviews = [audit_control(control, endpoint, plan["seed"] + 200000 + index * 11 + reviewer_index)
                       for reviewer_index, endpoint in enumerate(reviewers)]
            stream.write(json.dumps({"id": control["id"], "category": control["category"],
                                     "expected_matches": control["matches"], "reviews": reviews}) + "\n")
            stream.flush()
    records = rows(log)
    review_summary = []
    for reviewer_index, endpoint in enumerate(reviewers):
        selected = [record["reviews"][reviewer_index] for record in records]
        by_category = {}
        for category in ("clear", "ambiguous", "no_match"):
            group = [(record, record["reviews"][reviewer_index]) for record in records
                     if record["category"] == category]
            by_category[category] = {
                "role_match_decisions_correct": sum(role["matches_correct"]
                    for _, review in group if review.get("roles") for role in review["roles"].values()),
                "role_match_decisions": sum(2 for _, review in group if review.get("roles")),
                "both_roles_match_correct": sum(bool(review.get("roles")) and
                    all(role["matches_correct"] for role in review["roles"].values()) for _, review in group),
                "controls": len(group)}
        role_reviews = [role for review in selected if review.get("roles") for role in review["roles"].values()]
        evidence_checks = [role[key] for role in role_reviews
                           for key in ("request_evidence_valid", "job_evidence_valid")]
        effect_correct = sum(role["effect_correct"] for role in role_reviews)
        schema_valid = sum(review.get("schema_valid", False) for review in selected)
        match_threshold = all(by_category[c]["both_roles_match_correct"] >= 5
                              for c in ("clear", "ambiguous", "no_match"))
        review_summary.append({"model": endpoint.model, "provider": endpoint.config["provider"],
                               "schema_valid": schema_valid, "controls": len(selected),
                               "match_accuracy": by_category, "effect_correct": effect_correct,
                               "effect_decisions": len(role_reviews),
                               "evidence_valid": sum(evidence_checks),
                               "evidence_checks": len(evidence_checks),
                               "calibrated": (schema_valid == len(controls) and match_threshold
                                              and effect_correct >= 34 and sum(evidence_checks) >=
                                              int(.90 * len(evidence_checks)) if evidence_checks else False)})
    report = {"control_set": control_set, "controls": len(controls), "reviewer_results": review_summary,
              "rubric_calibrated_for_both": all(item["calibrated"] for item in review_summary),
              "prices": prices, "cumulative_cost_usd": str(budget.spent), "cap_usd": str(budget.cap),
              "interpretation": "Prompt/schema calibration only; not a scenario-quality or system-performance result."}
    write_json(out / "report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("author", "audit", "select", "evaluate", "followup", "adjudicate", "calibrate"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cap-usd", type=Decimal, required=True)
    parser.add_argument("--prior-spend-usd", type=Decimal, default=Decimal(0))
    parser.add_argument("--unreconciled-reserve-usd", type=Decimal, default=Decimal(0))
    parser.add_argument("--resume-partial", action="store_true")
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--reference-runs", type=Path)
    parser.add_argument("--prior-report", type=Path)
    parser.add_argument("--calibration-pair", choices=("reviewer_a", "reviewer_b"),
                        default="reviewer_a")
    parser.add_argument("--control-set", choices=("development", "validation"), default="development")
    args = parser.parse_args()
    if not args.cap_usd.is_finite() or args.cap_usd <= 0:
        parser.error("Supply the approved positive total cap")
    plan = read_json(args.plan)
    families = [plan[key]["family"].casefold()
                for key in ("author", "reviewer_a", "reviewer_b", "interpreter")]
    if len(set(families)) != len(families):
        parser.error("The author, two reviewers, and interpreter must use four distinct model families")
    prior_spend = Decimal(0)
    partial = None
    if args.stage == "evaluate":
        if args.prior_spend_usd != 0 or args.unreconciled_reserve_usd != 0 or args.resume_partial:
            parser.error("Evaluation carries forward authoring spend from freeze.json; omit --prior-spend-usd")
        if args.corpus is None:
            parser.error("Evaluation requires the frozen scenarios.json")
        frozen = read_json(args.corpus.with_name("freeze.json"))
        if (frozen["plan_hash"] != digest(plan) or frozen["corpus_hash"] != file_hash(args.corpus)
                or frozen["code"] != code_hashes()):
            parser.error("The plan, corpus, and evaluation code must match their frozen hashes")
        cards = read_json(args.corpus)
        counts = Counter(card["family"] for card in cards)
        if (not cards or len(cards) > plan["scenarios_per_domain"] * len(plan["domains"])
                or any(family not in plan["domains"] or count > plan["scenarios_per_domain"]
                       for family, count in counts.items())
                or len({card["id"] for card in cards}) != len(cards)):
            parser.error("The frozen corpus must be a unique subset of the planned balanced sample")
        prior_spend = Decimal(frozen["author_spend_usd"])
        if args.prior_report is not None:
            prior_report = read_json(args.prior_report)
            source_hash = frozen.get("source_corpus_hash", file_hash(args.corpus))
            if (prior_report.get("corpus_hash") != source_hash
                    or set(prior_report.get("accepted_ids", [])) != {card["id"] for card in cards}):
                parser.error("Prior blind audit must match and verify every selected scenario")
            prior_spend = Decimal(prior_report["cumulative_cost_usd"])
        elif len(cards) != plan["scenarios_per_domain"] * len(plan["domains"]):
            parser.error("A reduced evaluation corpus requires its matching blind-audit report")
    elif args.stage == "select":
        if (args.prior_spend_usd != 0 or args.unreconciled_reserve_usd != 0 or args.resume_partial
                or args.corpus is None or args.prior_report is None):
            parser.error("Selection requires the author corpus and its completed blind-audit report")
        frozen = read_json(args.corpus.with_name("freeze.json"))
        if (frozen.get("plan_hash") != digest(plan) or frozen.get("corpus_hash") != file_hash(args.corpus)
                or frozen.get("code") != code_hashes()):
            parser.error("The author corpus, plan, and code must match their frozen hashes")
        audit = read_json(args.prior_report)
        if audit.get("corpus_hash") != file_hash(args.corpus):
            parser.error("The audit report must match the author corpus")
    elif args.stage in {"followup", "audit", "adjudicate"}:
        if (args.prior_spend_usd != 0 or args.unreconciled_reserve_usd != 0
                or (args.resume_partial and args.stage != "audit")):
            parser.error("This stage carries forward spend from its frozen inputs")
        if args.corpus is None or (args.stage != "audit" and args.reference_runs is None):
            parser.error("This stage requires the frozen scenarios and its reference runs")
        frozen = read_json(args.corpus.with_name("freeze.json"))
        if frozen["plan_hash"] != digest(plan) or frozen["corpus_hash"] != file_hash(args.corpus):
            parser.error("The corpus and plan must match the frozen authoring record")
        reference_report = (read_json(args.reference_runs.with_name("report.json"))
                            if args.reference_runs is not None else None)
        if args.stage == "followup":
            reference = rows(args.reference_runs)
            counts = Counter(r["condition"] for r in reference)
            if (len(reference) != 960 or counts[BASELINE] != 240 or counts[PROPOSED] != 240):
                parser.error("Follow-up requires the complete 960-run reference with both primary conditions")
        elif args.stage == "audit" and len(read_json(args.corpus)) != plan["scenarios_per_domain"] * len(plan["domains"]):
            parser.error("Audit requires the complete frozen corpus")
        elif args.stage == "audit" and args.resume_partial:
            manifest_path = args.out / "manifest.json"
            audit_log = args.out / "audit.jsonl"
            if not manifest_path.is_file() or not audit_log.is_file():
                parser.error("Resuming audit requires its existing manifest and partial log")
            audit_manifest = read_json(manifest_path)
            if audit_manifest.get("corpus_hash") != file_hash(args.corpus):
                parser.error("Partial audit manifest does not match the frozen corpus")
            completed_records = rows(audit_log)
            logged_cost = sum((Decimal(str(call.get("cost_usd") or 0))
                               for record in completed_records for review in record.get("reviews", [])
                               for call in review.get("calls", [])), Decimal(0))
            prior_spend = Decimal(audit_manifest["cumulative_spend_before_audit_usd"]) + logged_cost
        elif args.stage == "audit" and args.reference_runs is None:
            prior_spend = Decimal(frozen["author_spend_usd"])
        elif args.stage == "adjudicate":
            audit_report = reference_report
            if (audit_report.get("scenarios") != 120 or len(audit_report.get("needs_triage_ids", [])) == 0):
                parser.error("Adjudication requires a complete audit report with triage items")
        if reference_report is not None:
            prior_spend = Decimal(reference_report["cumulative_cost_usd"])
    elif args.stage == "calibrate":
        if not args.prior_spend_usd.is_finite() or args.prior_spend_usd < 0:
            parser.error("Calibration requires finite, nonnegative prior study spend")
        if args.unreconciled_reserve_usd != 0 or args.resume_partial:
            parser.error("Calibration does not accept an unreconciled reserve or authoring resume")
        prior_spend = args.prior_spend_usd
    else:
        if not args.prior_spend_usd.is_finite() or args.prior_spend_usd < 0:
            parser.error("Supply a finite, nonnegative prior spend")
        if not args.unreconciled_reserve_usd.is_finite() or args.unreconciled_reserve_usd < 0:
            parser.error("Supply a finite, nonnegative unreconciled reserve")
        prior_spend = args.prior_spend_usd
        if args.resume_partial:
            try:
                partial = restore_partial_author(plan, args.out)
            except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                parser.error(f"Cannot safely resume partial authoring: {exc}")
            prior_spend += partial[-1]
    budget = Budget(args.cap_usd, prior_spend + args.unreconciled_reserve_usd)
    budget.unreconciled_reserve = args.unreconciled_reserve_usd
    if args.stage == "author":
        if args.resume_partial:
            author_corpus(plan, budget, args.out, partial=partial)
        else:
            args.out.mkdir(parents=True, exist_ok=False)
            author_corpus(plan, budget, args.out)
    elif args.stage == "evaluate":
        args.out.mkdir(parents=True, exist_ok=False)
        evaluate(plan, budget, args.corpus, args.out)
    elif args.stage == "select":
        try:
            select_audited_corpus(plan, args.corpus, args.prior_report, args.out)
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            parser.error(f"Cannot select the audited corpus: {exc}")
    elif args.stage == "followup":
        args.out.mkdir(parents=True, exist_ok=False)
        followup(plan, budget, args.corpus, args.reference_runs, args.out)
    elif args.stage == "audit":
        args.out.mkdir(parents=True, exist_ok=args.resume_partial)
        audit_corpus(plan, budget, args.corpus, args.reference_runs, args.out,
                     resume=args.resume_partial)
    elif args.stage == "adjudicate":
        args.out.mkdir(parents=True, exist_ok=False)
        adjudicate_corpus(plan, budget, args.corpus, args.reference_runs, args.out)
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        calibrate_audit(plan, budget, args.out, args.calibration_pair, args.control_set)


if __name__ == "__main__":
    main()
