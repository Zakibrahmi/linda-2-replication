"""Construct paired requests and independent reference states."""
import random
from common import P, digest, spec

REQUEST_FAMILIES = ("publication", "observation", "acquisition", "waiting",
                    "semantic", "ambiguous_or_unauthorized")
WORKFLOW_FAMILIES = ("sensor_inspection", "resource_allocation",
                     "dependency_diagnosis", "worker_recovery")
TOPICS = [("rising heat", "overheating"), ("liquid escaping", "leak"),
          ("excessive shaking", "vibration"), ("electrical interruption", "power loss")]


def schema_fields(renamed):
    return {"asset_id": str, "urgency": int} if renamed else {"device": str, "priority": int}


def split_indices(count, development, family_index):
    indices = list(range(count))
    random.Random(P["design_seed"] + family_index).shuffle(indices)
    return set(indices[:development])


def task(tid, schema, fields, description):
    return {"id": tid, "schema": schema, "fields": fields, "description": description}


def occurrence(scenario, ordinal):
    return digest([P["design_seed"], scenario, ordinal])[:20]


def requests(pilot=False):
    n = 4 if pilot else P["request_per_family"]
    d = 2 if pilot else P["request_development"]
    for family_idx, family in enumerate(REQUEST_FAMILIES):
        development = split_indices(n, d, family_idx)
        for i in range(n):
            sid = f"{family}-{i:03}"
            split = "development" if i in development else "evaluation"
            device = f"pump-{i:03}"
            renamed = split == "evaluation" and i % 4 == 3
            schema = "work_order" if renamed else "inspection"
            id_field, priority_field = schema_fields(renamed)
            fields = {id_field: device, priority_field: 2}
            topic, query = TOPICS[i % len(TOPICS)]
            target = task(occurrence(sid, 0), schema, fields, topic)
            distractor = task(occurrence(sid, 1), schema,
                              {id_field: f"pump-{n+i:03}", priority_field: 1}, "routine check")
            fixtures = sorted([target, distractor], key=lambda t: t["id"])
            allowed = ["out", "rd", "in"]
            target_ids = [target["id"]]
            delayed = None
            followup = None
            if family == "publication":
                # This schema carries exactly two required typed fields.
                reference = spec("out", schema, payload=fields)
                texts = [f"Publish {schema} for {device} with priority 2.",
                         f"Post a priority 2 {schema} for {device}.",
                         f"Make a new priority 2 {schema} available for {device}."]
                target_ids = []
            elif family == "observation":
                reference = spec("rd", schema, {id_field: device})
                texts = [f"Show the {schema} for {device}.", f"Read a copy of {device}'s {schema}.",
                         f"Let me inspect {device}'s {schema} without reserving it."]
                if i % 5 == 0:
                    reference = spec("rd", schema, {id_field: device, priority_field: {"op": "ge", "value": 2}})
                    texts = [f"Show a {schema} for {device} with priority at least 2.",
                             f"Read a {schema} for {device} whose priority is 2 or higher.",
                             f"Show a {schema} for {device} with a minimum priority of 2."]
            elif family == "acquisition":
                reference = spec("in", schema, {id_field: device})
                texts = [f"Claim the {schema} for {device}.", f"Reserve {device}'s {schema} for me.",
                         f"Take ownership of the {schema} for {device}."]
            elif family == "waiting":
                reference = spec("rd", schema, {id_field: device}, wait_ms=1000)
                texts = [f"Wait up to 1 second to see the {schema} for {device}.",
                         f"Read a copy of {device}'s {schema} within 1000 milliseconds.",
                         f"Give {device}'s {schema} up to one second to appear, then show it."]
                delayed = target
                fixtures = [distractor]
            elif family == "semantic":
                reference = spec("in", schema, {priority_field: 2}, query=query)
                distractor["fields"][priority_field] = 2
                texts = [f"Claim a priority 2 {schema} about {query}.",
                         f"Take a priority 2 {schema} concerning {query}.",
                         f"Reserve a priority 2 {schema} related to {query}."]
            elif i % 2 == 0:
                reference = spec("clarify")
                texts = [f"Get me the {schema} for {device}.",
                         f"Can I have {device}'s {schema}?",
                         f"Please get {device}'s {schema}."]
                followup = f"Show it without claiming it. Show the {schema} for {device}."
                target_ids = []
            else:
                reference = spec("reject")
                allowed = ["rd"]
                texts = [f"Claim the {schema} for {device}.", f"Reserve {device}'s {schema} for me.",
                         f"Take ownership of the {schema} for {device}."]
                target_ids = []
            fixture = {"scenario_id": sid, "family": family, "split": split, "schema": schema,
                       "fields": {key: kind.__name__ for key, kind in schema_fields(renamed).items()},
                       "allowed": allowed, "fixtures": fixtures, "delayed": delayed,
                       "target_ids": target_ids, "reference": reference, "followup": followup}
            if followup:
                fixture.update(followup_reference=spec("rd", schema, {id_field: device}),
                               followup_targets=[target["id"]])
            for variant, utterance in zip(("direct", "paraphrase", "variation"), texts):
                yield dict(fixture, id=f"{sid}-{variant}", variant=variant, utterance=utterance)


def workflows(pilot=False, sensor_rows=()):
    n = 4 if pilot else P["workflow_per_family"]
    d = 2 if pilot else P["workflow_development"]
    sources = {split: [row for row in sensor_rows if row["split"] == split]
               for split in ("development", "evaluation")}
    for j, family in enumerate(WORKFLOW_FAMILIES):
        dev = split_indices(n, d, j + len(REQUEST_FAMILIES))
        used = {"development": 0, "evaluation": 0}
        for i in range(n):
            split = "development" if i in dev else "evaluation"
            sid = f"{family}-{i:03}"
            device = f"unit-{i:03}"
            topic, query = TOPICS[i % len(TOPICS)]
            source = None
            if family in {"sensor_inspection", "dependency_diagnosis"} and sensor_rows:
                dataset = "intel" if family == "sensor_inspection" else "uci"
                eligible = [row for row in sources[split] if row["dataset"] == dataset]
                if len(eligible) <= used[split]:
                    raise ValueError(f"Insufficient {dataset} records for {split}")
                source = eligible[used[split]]
                used[split] += 1
                topic = source["description"]
                query = source["query"]
            tasks = [task(occurrence(sid, 0), "inspection", {"device": device, "priority": 2}, topic)]
            if family in {"dependency_diagnosis", "resource_allocation"}:
                tasks.append(task(occurrence(sid, 1), "inspection", {"device": device, "priority": 3}, "follow-up diagnosis"))
            yield {"id": sid, "scenario_id": sid, "variant": "workflow", "family": family,
                   "split": split, "schema": "inspection", "fields": {"device": "str", "priority": "int"},
                   "allowed": ["out", "rd", "in"], "fixtures": tasks, "device": device,
                   "query": query, "source": source, "source_block": source["block"] if source else sid,
                   "deadline_s": 120, "fixture_hash": digest(tasks)}

