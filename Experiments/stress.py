"""Deterministic fault probes and load measurements for RQ2."""
from concurrent.futures import ThreadPoolExecutor
import multiprocessing
import threading
import time

from common import P, spec
from corpus import task
from runtime import Store

REFERENCE = spec("in", where={"device": "pump-01"})


def crash_worker(path, representation, env, boundary):
    Store(path, representation).execute("retry", "same-key", env, REFERENCE, fault=boundary)


def crash_at(path, representation, env, boundary):
    context = multiprocessing.get_context("spawn")
    proc = context.Process(target=crash_worker, args=(path, representation, env, boundary))
    proc.start()
    proc.join(P["endpoint_timeout_seconds"])
    if proc.is_alive():
        proc.kill()
        proc.join()
        raise TimeoutError("Fault probe child did not exit")
    return proc.exitcode


def fault_probes(path, representation="linda", worker_count=4, description="hot"):
    store = Store(path, representation)
    store.seed([task("probe", "inspection", {"device": "pump-01", "priority": 2}, description)])
    env = {"utterance": "claim pump-01", "policy_version": 1}
    read_before = store.snapshot()
    read = store.execute("reader", "read", env, spec("rd", where={"device": "pump-01"}))
    read_ok = read["status"] == "SUCCESS" and read_before == store.snapshot()
    first_exit = crash_at(path, representation, env, "process_before_commit")
    store = Store(path, representation)
    rollback = store.snapshot()[0]["status"] == "available" and store.receipt("retry", "same-key") is None
    second_exit = crash_at(path, representation, env, "process_after_commit")
    store = Store(path, representation)
    recovery = store.execute("retry", "same-key", env, REFERENCE)
    same_key = recovery["status"] == "SUCCESS" and recovery == store.receipt("retry", "same-key")
    changed = store.execute("retry", "same-key", dict(env, utterance="different"), REFERENCE)
    lease_end = store.snapshot()[0]["lease_until"]
    store.recover(lease_end)
    stale = store.complete("probe", "retry", recovery["generation"], "stale")
    barrier = threading.Barrier(worker_count, timeout=P["sqlite_busy_seconds"])
    preselected = store.discover(REFERENCE)[0]
    def race(i):
        barrier.wait()
        return store.execute(f"contender-{i}", "race", env, REFERENCE, candidate=preselected)
    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        outcomes = list(pool.map(race, range(worker_count)))
    store.advance_policy()
    stale_policy = store.execute("writer", "stale", env, spec(
        "out", payload={"device": "new", "priority": 1}))
    correct = {
        "read_preserved": read_ok,
        "rollback_before_commit": rollback,
        "receipt_replayed": same_key,
        "changed_key_rejected": changed["status"] == "KEY_CONFLICT",
        "stale_completion_rejected": not stale,
        "exclusive_acquisition": sum(x["status"] == "SUCCESS" for x in outcomes) == 1,
        "stale_policy_rejected": stale_policy["status"] == "STALE_POLICY",
        "both_process_failures_injected": (first_exit, second_exit) == (71, 72),
        "single_committed_effect": sum(
            e["event"] == "in" and e["status"] == "SUCCESS" and e["caller"] == "retry"
            for e in store.trace()) == 1,
    }
    return {"checks": correct, "representation": representation,
            "workers": worker_count, "outcomes": outcomes, "trace": store.trace()}


def matcher_grid(directory, encoder, top_k, threshold, repeats=10):
    for n in P["tuple_grid"]:
        store = Store(directory / f"matcher-{n}.db")
        store.seed([task(str(i), "inspection", {"device": f"pump-{i}", "priority": 2},
                         f"Inspection for pump {i} after a temperature rise") for i in range(n)])
        query = spec("rd", where={"priority": 2}, query="overheating")
        store.discover(query, encoder, top_k, threshold)
        for workers in P["worker_grid"]:
            def measure(i):
                started = time.perf_counter()
                found = store.discover(query, encoder, top_k, threshold)
                return {"workers": workers, "tuples": n, "iteration": i,
                        "candidate_count": len(found), "seconds": time.perf_counter() - started}
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for result in pool.map(measure, range(repeats * workers)):
                    yield result

