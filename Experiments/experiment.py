"""Embedded Linda experiment entry point. Run python experiment.py --help."""
import argparse
from collections import Counter
import importlib.metadata
from itertools import product
import json
import platform
import random
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

from analysis import analyze, screening_summary
from common import P, ROOT, canonical, digest, file_hash, read_json, rows, write_json, write_rows
from corpus import requests, workflows
from data import fetch, prepare
from measure import energy
from models import Encoder, Endpoint, ModelFailure, annotate
from runner import CONDITIONS, request_run, spec_matches, workflow_run
from runtime import InvalidSpec, Store, validate
from stress import fault_probes, matcher_grid


def make_corpus(args):
    directory = args.out
    sources = args.sensor_records
    if not args.pilot and sources is None:
        raise ValueError("The full workflow corpus requires --sensor-records")
    directory.mkdir(parents=True, exist_ok=False)
    request_cases = list(requests(args.pilot))
    workflow_cases = list(workflows(args.pilot, rows(sources) if sources else ()))
    write_rows(directory / "requests.jsonl", request_cases)
    write_rows(directory / "workflows.jsonl", workflow_cases)
    write_json(directory / "corpus.json", {"pilot": args.pilot, "protocol": digest(P),
               "requests": file_hash(directory / "requests.jsonl"),
               "workflows": file_hash(directory / "workflows.jsonl"),
               "sensor_records": file_hash(sources) if sources else None,
               "sensor_sources": read_json(sources.with_name("sources.json")) if sources else None,
               "request_counts": dict(Counter(r["split"] for r in request_cases)),
               "workflow_counts": dict(Counter(r["split"] for r in workflow_cases))})


def load_cases(corpus_dir, suite):
    manifest = read_json(corpus_dir / "corpus.json")
    key = "requests" if suite == "request" else "workflows"
    path = corpus_dir / f"{key}.jsonl"
    if manifest["protocol"] != digest(P) or manifest[key] != file_hash(path):
        raise ValueError("Corpus or protocol changed")
    return manifest, rows(path)


def load_endpoints(path):
    config = read_json(path)
    if set(config) != {"interpreter", "annotator_a", "annotator_b"}:
        raise ValueError("Supply exactly the interpreter and two annotators")
    for entry in config.values():
        if set(entry) - {"url", "model", "family", "revision", "dialect", "key_env", "provider"}:
            raise ValueError("Unexpected endpoint field. Set keys by environment variable.")
        if not entry.get("family") or not entry.get("revision") or "REPLACE" in canonical(entry):
            raise ValueError("Supply actual model families, endpoints, and immutable revisions")
    annotators = [config[name] for name in ("annotator_a", "annotator_b")]
    if len({x["family"].lower() for x in [config["interpreter"], *annotators]}) != 3:
        raise ValueError("The annotators and interpreter must use different model families")
    if len({x["model"].lower() for x in [config["interpreter"], *annotators]}) != 3:
        raise ValueError("The annotators and interpreter must use distinct checkpoints")
    return config


def annotation(args):
    _, cases = load_cases(args.corpus, "request")
    if args.split == "development":
        cases = [case for case in cases if case["split"] == "development"]
    config = load_endpoints(args.endpoints)
    endpoints = [Endpoint(config[name]) for name in ("annotator_a", "annotator_b")]
    args.out.mkdir(parents=True, exist_ok=False)
    log = args.out / "labels.jsonl"
    output = []
    with log.open("x", encoding="utf-8") as stream:
        for case in cases:
            labels = []
            raw = []
            for endpoint in endpoints:
                calls = []
                try:
                    label = annotate(endpoint, case, calls)
                    validate(label["interpretation"], case["schema"], case["fields"], case["allowed"])
                except (ModelFailure, InvalidSpec, KeyError, TypeError) as exc:
                    label = None
                    calls.append({"validation_error": type(exc).__name__})
                labels.append(label)
                raw.append(calls)
            accepted = all(label is not None and spec_matches(label["interpretation"], case["reference"])
                           and label["target_ids"] == sorted(case["target_ids"]) for label in labels)
            if accepted:
                reason = "match"
            elif None in labels:
                reason = "missing_or_invalid"
            elif (labels[0]["interpretation"] != labels[1]["interpretation"]
                  or labels[0]["target_ids"] != labels[1]["target_ids"]):
                reason = "disputed"
            else:
                reason = "scenario_mismatch"
            record = {k: case[k] for k in ("id", "scenario_id", "split", "family", "variant")}
            record.update(eligible=accepted, labels=labels, raw=raw, reason=reason)
            output.append(record)
            stream.write(canonical(record) + "\n")
            stream.flush()
    write_json(args.out / "summary.json", screening_summary(output))
    write_json(args.out / "freeze.json", {
        "corpus_sha256": file_hash(args.corpus / "requests.jsonl"),
        "labels_sha256": file_hash(log), "eligible_ids": [r["id"] for r in output if r["eligible"]],
        "rows": len(output), "split": args.split, "protocol": digest(P),
        "annotators": [config[name] for name in ("annotator_a", "annotator_b")],
        "annotation_script_sha256": {name: file_hash(ROOT / name) for name in ("models.py", "experiment.py")}})
    print(f"Screened {len(output)} requests. {sum(r['eligible'] for r in output)} eligible.")


def calibrate(args):
    manifest, cases = load_cases(args.corpus, "workflow")
    revision = args.encoder_revision
    if not args.smoke and not revision_pin(revision):
        raise ValueError("Pin --encoder-revision to a model repository commit")
    encoder = Encoder(revision, args.smoke)
    dev = [c for c in cases if c["split"] == "development"]
    grid = []
    with tempfile.TemporaryDirectory(prefix="el2-calibration-") as d:
        path = Path(d) / "workflow.db"
        for k, threshold in product(P["top_k_grid"], P["threshold_grid"]):
            settings = {"top_k": k, "threshold": threshold}
            outcomes = []
            for case in dev:
                result = workflow_run(path, case, "Oracle-Linda", None, encoder, settings,
                                      P["seeds"][0], True, P["workers"], P["tuples"])
                remove_database(path)
                outcomes.append({"id": case["id"], "completed": result["violation_free_complete"],
                                 "incorrect_effect": result["wrong_effect"]})
            grid.append(dict(settings, completed=sum(r["completed"] for r in outcomes),
                             incorrect_effects=sum(r["incorrect_effect"] for r in outcomes),
                             cases=outcomes))
    selected = max(grid, key=lambda g: (g["completed"], -g["incorrect_effects"],
                                       -g["top_k"], g["threshold"]))
    write_json(args.out, {"selected": {key: selected[key] for key in ("top_k", "threshold")}, "grid": grid,
               "encoder_revision": revision, "smoke": args.smoke, "protocol": digest(P),
               "workflow_corpus_sha256": manifest["workflows"],
               "objective": "Violation-free development workflow completion with Oracle-Linda"})
    print({k: v for k, v in selected.items() if k != "cases"})


def revision_pin(revision):
    return isinstance(revision, str) and len(revision) == 40 and all(c in "0123456789abcdef" for c in revision)


def read_retrieval(args, manifest):
    if args.smoke and args.retrieval is None:
        return {"top_k": 4, "threshold": 0}, None
    if args.retrieval is None:
        raise ValueError("Supply a development-frozen --retrieval file")
    config = read_json(args.retrieval)
    if (config["workflow_corpus_sha256"] != manifest["workflows"] or config["protocol"] != digest(P)
            or config["smoke"] != args.smoke):
        raise ValueError("Retrieval calibration must match corpus and run mode")
    if not args.smoke and not revision_pin(config["encoder_revision"]):
        raise ValueError("Use a 40-character encoder commit")
    return config["selected"], config["encoder_revision"]


def hardware_manifest(args):
    if args.device is None:
        return None
    info = read_json(args.device)
    required = {"device", "power_mode", "cooling", "inference_commit", "thread_count",
                "model_sha256", "tokenizer_sha256", "quantization", "offload_layers", "engine_flags"}
    if required - info.keys() or any(info[key] is None or info[key] == "" for key in required):
        raise ValueError("Fill the device manifest fields in device.example.json")
    if "REPLACE" in canonical(info):
        raise ValueError("Device manifest still contains placeholders")
    return info


def monitor(pid):
    if pid is None:
        return None
    import psutil
    proc = psutil.Process(pid)
    return {"server_tree_rss_bytes": sum(x.memory_info().rss for x in [proc, *proc.children(recursive=True)]),
            "runner_rss_bytes": psutil.Process().memory_info().rss,
            "temperature_c": {name: [item.current for item in readings]
                              for name, readings in getattr(psutil, "sensors_temperatures", lambda: {})().items()}}


def remove_database(path):
    for suffix in ("", "-wal", "-shm"):
        Path(str(path) + suffix).unlink(missing_ok=True)


def run(args):
    manifest, cases = load_cases(args.corpus, args.suite)
    config = None if args.smoke else load_endpoints(args.endpoints)
    if not args.smoke and manifest["pilot"] and args.split == "evaluation":
        raise ValueError("Use the full corpus for held-out runs")
    dialect = config["interpreter"].get("dialect", "llama.cpp") if config else None
    if args.remote_pilot:
        if (dialect != "openrouter" or args.smoke or args.suite != "request" or
                args.split != "development" or args.device or args.server_pid):
            raise ValueError("--remote-pilot requires OpenRouter and development requests without edge measurement flags")
    elif config and dialect != "llama.cpp":
        raise ValueError("Use --remote-pilot for OpenRouter. Measured interpreters require llama.cpp")
    cases = [case for case in cases if case["split"] == args.split]
    if args.remote_pilot and args.retrieval is None:
        cases = [case for case in cases if case["family"] != "semantic"]
        retrieval, revision = {"top_k": 4, "threshold": 0}, None
    else:
        retrieval, revision = read_retrieval(args, manifest)
    freeze_hash = None
    eligible = None
    if args.suite == "request" and args.split == "evaluation" and not args.smoke:
        if not args.screening:
            raise ValueError("Freeze both annotations before held-out request evaluation")
        freeze_path = args.screening / "freeze.json"
        freeze = read_json(freeze_path)
        if (freeze["split"] != "all" or freeze["rows"] != sum(manifest["request_counts"].values()) or
                freeze["corpus_sha256"] != manifest["requests"] or freeze["protocol"] != digest(P) or
                freeze["labels_sha256"] != file_hash(args.screening / "labels.jsonl") or
                freeze["annotators"] != [config[n] for n in ("annotator_a", "annotator_b")]):
            raise ValueError("Screening provenance does not match the corpus or annotator configuration")
        eligible = set(freeze["eligible_ids"])
        if not any(c["id"] in eligible for c in cases):
            raise ValueError("No eligible held-out requests")
        freeze_hash = file_hash(freeze_path)
    device = hardware_manifest(args)
    if args.server_pid and not device:
        raise ValueError("Supply --device when measuring a server process")
    if args.workers < 1 or args.tuples < 2:
        raise ValueError("Expected at least one worker and two tuples")
    args.out.mkdir(parents=True, exist_ok=False)
    conditions = args.conditions
    if len(set(conditions)) != len(conditions):
        raise ValueError("Repeated conditions")
    seeds = args.seeds or ([P["seeds"][0]] if args.smoke or args.remote_pilot else P["seeds"])
    if len(set(seeds)) != len(seeds):
        raise ValueError("Repeated seeds")
    endpoint = Endpoint(config["interpreter"]) if config else None
    encoder = None if args.remote_pilot and args.retrieval is None else Encoder(revision, args.smoke)
    run_func = request_run if args.suite == "request" else workflow_run
    extra = {} if args.suite == "request" else {"workers": args.workers, "tuple_count": args.tuples}
    with tempfile.TemporaryDirectory(prefix="el2-warmup-") as d:
        warmup_seconds = []
        if endpoint:
            for i, case in enumerate(c for c in load_cases(args.corpus, args.suite)[1]
                                     if c["split"] == "development" and
                                     (encoder is not None or c["family"] != "semantic")):
                if i == args.warmup:
                    break
                warm = run_func(Path(d) / f"warm-{i}.db", case, conditions[0], endpoint, encoder,
                                retrieval, seeds[0], args.greedy, **extra)
                if args.remote_pilot and warm["reply"]["status"] == "MODEL_ERROR":
                    raise ModelFailure(f"Remote warm-up failed: {warm['error']}")
                warmup_seconds.append(warm["seconds"])
    log = args.out / "runs.jsonl"
    started = time.time()
    write_json(args.out / "manifest.json", {
        "suite": args.suite, "split": args.split, "smoke": args.smoke, "corpus": manifest,
        "remote_pilot": args.remote_pilot, "semantic_encoder_enabled": encoder is not None,
        "screening_sha256": freeze_hash, "conditions": conditions, "seeds": seeds,
        "retrieval_sha256": file_hash(args.retrieval) if args.retrieval else None,
        "workers": args.workers, "tuples": args.tuples, "greedy": args.greedy,
        "protocol": P, "retrieval": retrieval, "encoder_revision": revision,
        "endpoints": config, "device": device, "server_pid": args.server_pid,
        "platform": platform.platform(), "python": sys.version, "sqlite": sqlite3.sqlite_version,
        "packages": sorted((d.metadata.get("Name", ""), d.version) for d in importlib.metadata.distributions()),
        "code_sha256": {p.name: file_hash(p) for p in ROOT.glob("*.py")},
        "warmup_seconds": warmup_seconds, "workload_started_epoch": started})
    count = 0
    rng = random.Random(P["design_seed"])
    with log.open("x", encoding="utf-8") as stream, tempfile.TemporaryDirectory(prefix="el2-run-") as d:
        for seed in seeds:
            block = list(cases)
            rng.shuffle(block)
            for case in block:
                order = list(conditions)
                rng.shuffle(order)
                for mode in order:
                    sample_before = monitor(args.server_pid)
                    path = Path(d) / "case.db"
                    result = run_func(path, case, mode, endpoint, encoder, retrieval, seed, args.greedy, **extra)
                    result["resource_before"] = sample_before
                    result["resource_after"] = monitor(args.server_pid)
                    remove_database(path)
                    result.update({key: case[key] for key in ("id", "scenario_id", "variant", "family", "schema")})
                    result.update(seed=seed, condition=mode, source_block=case.get("source_block", case["scenario_id"]),
                                  stratum="diagnostic" if eligible is not None and case["id"] not in eligible else "primary")
                    stream.write(canonical(result) + "\n")
                    stream.flush()
                    count += 1
                    if count % 100 == 0:
                        print(f"{count} runs recorded", flush=True)
    write_json(args.out / "complete.json", {"rows": count, "sha256": file_hash(log),
               "workload_ended_epoch": time.time()})
    print(f"Recorded {count} runs in {args.out}")


def stress(args):
    args.out.mkdir(parents=True, exist_ok=False)
    worker_grid = [4] if args.pilot else P["worker_grid"]
    checks = [fault_probes(args.out / f"{kind}-{n}.db", kind, n)
              for kind, n in product(("linda", "table"), worker_grid)]
    write_rows(args.out / "faults.jsonl", checks)
    failed = [(r["representation"], r["workers"], name) for r in checks
              for name, passed in r["checks"].items() if not passed]
    if failed:
        raise RuntimeError(f"Fault checks failed: {failed}")
    if args.matcher:
        if not args.pilot and not revision_pin(args.encoder_revision):
            raise ValueError("Pin --encoder-revision for a measured matcher grid")
        encoder = Encoder(args.encoder_revision, args.pilot)
        write_rows(args.out / "matcher.jsonl",
                   matcher_grid(args.out, encoder, args.top_k, args.threshold, args.repeats))
    print(f"Passed {sum(len(r['checks']) for r in checks)} fault checks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    def command(name, func):
        p = sub.add_parser(name, description=func.__doc__)
        p.set_defaults(func=func)
        return p
    p = command("fetch-data", lambda a: fetch(a.out))
    p.add_argument("--out", type=Path, required=True)
    p = command("prepare-data", lambda a: prepare(a.intel, a.uci, a.out))
    for name in ("intel", "uci", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p = command("corpus", make_corpus)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sensor-records", type=Path)
    p.add_argument("--pilot", action="store_true")
    p = command("annotate", annotation)
    for name in ("corpus", "endpoints", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--split", choices=("development", "all"), default="all")
    p = command("calibrate", calibrate)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--encoder-revision")
    p.add_argument("--smoke", action="store_true")
    p = command("run", run)
    for name in ("corpus", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("endpoints", "screening", "retrieval", "device"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--suite", choices=("request", "workflow"), required=True)
    p.add_argument("--split", choices=("development", "evaluation"), default="development")
    p.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--workers", type=int, default=P["workers"])
    p.add_argument("--tuples", type=int, default=P["tuples"])
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--server-pid", type=int)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--remote-pilot", action="store_true")
    p = command("stress", stress)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--matcher", action="store_true")
    p.add_argument("--encoder-revision")
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--threshold", type=float, default=0)
    p.add_argument("--repeats", type=int, default=10)
    p = command("analyze", lambda a: write_json(a.out, analyze(a.run, a.draws)))
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--draws", type=int)
    p = command("energy", lambda a: write_json(a.out, energy(
        a.run, a.meter, a.idle_meter, a.idle_start, a.idle_end, a.max_gap, a.calibration)))
    for name in ("run", "out", "meter", "idle-meter"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("idle-start", "idle-end", "max-gap"):
        p.add_argument("--" + name, type=float, required=True)
    p.add_argument("--calibration", required=True)
    args = parser.parse_args()
    if args.func is run and not args.smoke and not args.endpoints:
        parser.error("run requires --endpoints unless --smoke is used")
    if getattr(args, "draws", None) is not None and args.draws < 1:
        parser.error("--draws must be positive")
    if getattr(args, "warmup", 0) < 0:
        parser.error("--warmup must be nonnegative")
    args.func(args)


if __name__ == "__main__":
    main()

