"""Transactional Linda reference runtime with a shared task-table control."""
from contextlib import contextmanager
from datetime import datetime
import json
import operator
import os
import sqlite3
import time
import uuid

from common import EFFECT, P, TERMINAL, canonical, digest


class InjectedFailure(Exception):
    pass


class InvalidSpec(ValueError):
    pass


COMPARISONS = {"lt": operator.lt, "le": operator.le, "gt": operator.gt, "ge": operator.ge}


def typed(value, kind):
    if kind == "timestamp":
        try:
            moment = datetime.fromisoformat(value)
            return moment.tzinfo is not None
        except (ValueError, TypeError):
            return False
    return type(value).__name__ == kind


def valid_predicate(predicate, kind):
    if typed(predicate, kind):
        return True
    if not isinstance(predicate, dict) or set(predicate) != {"op", "value"}:
        return False
    op, value = predicate["op"], predicate["value"]
    if op == "in":
        return isinstance(value, list) and bool(value) and all(typed(x, kind) for x in value)
    if op == "eq":
        return typed(value, kind)
    return isinstance(op, str) and op in COMPARISONS and kind in {"int", "timestamp"} and typed(value, kind)


def satisfies(value, predicate):
    if not isinstance(predicate, dict):
        return value == predicate
    op, bound = predicate["op"], predicate["value"]
    if op == "eq":
        return value == bound
    if op == "in":
        return value in bound
    if type(value) is int and type(bound) is int:
        return COMPARISONS[op](value, bound)
    if typed(value, "timestamp") and typed(bound, "timestamp"):
        return COMPARISONS[op](datetime.fromisoformat(value), datetime.fromisoformat(bound))
    return False


def validate(s, schema, fields, allowed, effect_check=True, span_check=False, utterance=""):
    if not isinstance(s, dict):
        raise InvalidSpec("Expected an object")
    op = s.get("operation")
    if not isinstance(op, str):
        raise InvalidSpec("Missing operation")
    if op in TERMINAL:
        if set(s) != {"operation"}:
            raise InvalidSpec("Terminal decisions carry only an operation")
        return
    needed = {"operation", "schema", "constraints", "payload", "query", "wait_ms"}
    if not needed <= s.keys() or set(s) - needed - {"expected_effect", "spans"}:
        raise InvalidSpec("Unexpected or missing fields")
    if op not in EFFECT or op not in allowed or s["schema"] != schema:
        raise InvalidSpec("Operation or schema is unauthorized")
    if effect_check and s.get("expected_effect") != EFFECT[op]:
        raise InvalidSpec("Operation and effect disagree")
    if type(s["wait_ms"]) is not int or not 0 <= s["wait_ms"] <= P["max_wait_ms"]:
        raise InvalidSpec("Waiting bound is invalid")
    if not isinstance(s["query"], str):
        raise InvalidSpec("Expected a text query")
    for item, check in ((s["payload"], typed), (s["constraints"], valid_predicate)):
        if not isinstance(item, dict) or any(key not in fields or not check(value, fields[key])
                                              for key, value in item.items()):
            raise InvalidSpec("Unknown field, invalid predicate, or type mismatch")
    if op == "out":
        if set(s["payload"]) != set(fields) or s["constraints"] or s["query"] or s["wait_ms"]:
            raise InvalidSpec("Publication requires all fields and a nowait policy")
    elif s["payload"]:
        raise InvalidSpec("Retrieval cannot supply a payload")
    if span_check:
        spans = s.get("spans")
        if not isinstance(spans, list) or not spans or any(
            not isinstance(x, str) or not x.strip() or x not in utterance for x in spans
        ):
            raise InvalidSpec("Expected verbatim supporting spans")


class Store:
    def __init__(self, path, representation="linda"):
        self.path = path
        self.representation = representation
        with self.connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY, schema TEXT NOT NULL, fields TEXT NOT NULL,
                    description TEXT NOT NULL, version INTEGER NOT NULL DEFAULT 0,
                    generation INTEGER NOT NULL DEFAULT 0, owner TEXT, lease_until REAL,
                    status TEXT NOT NULL DEFAULT 'available', result TEXT);
                CREATE TABLE IF NOT EXISTS tuples (
                    id TEXT PRIMARY KEY REFERENCES tasks(id));
                CREATE TABLE IF NOT EXISTS receipts (
                    caller TEXT, key TEXT, envelope TEXT NOT NULL, specification TEXT NOT NULL,
                    reply TEXT, PRIMARY KEY(caller,key));
                CREATE TABLE IF NOT EXISTS events (
                    seq INTEGER PRIMARY KEY, name TEXT NOT NULL, detail TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS policy (
                    singleton INTEGER PRIMARY KEY CHECK(singleton=1), version INTEGER NOT NULL);
                INSERT OR IGNORE INTO policy VALUES(1,1);
                CREATE INDEX IF NOT EXISTS tasks_status_schema ON tasks(status,schema);
            """)

    @contextmanager
    def connection(self, write=False):
        db = sqlite3.connect(self.path, timeout=P["sqlite_busy_seconds"], isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA synchronous=FULL")
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
            if write:
                db.commit()
        except BaseException:
            if write:
                db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def event(db, name, **detail):
        db.execute("INSERT INTO events(name,detail) VALUES(?,?)", (name, canonical(detail)))

    def insert(self, db, task):
        db.execute("INSERT INTO tasks(id,schema,fields,description) VALUES(?,?,?,?)",
                   (task["id"], task["schema"], canonical(task["fields"]), task["description"]))
        if self.representation == "linda":
            db.execute("INSERT INTO tuples VALUES(?)", (task["id"],))

    def seed(self, tasks):
        with self.connection(True) as db:
            for task in tasks:
                self.insert(db, task)

    def policy_version(self):
        with self.connection() as db:
            return db.execute("SELECT version FROM policy").fetchone()[0]

    def advance_policy(self):
        with self.connection(True) as db:
            db.execute("UPDATE policy SET version=version+1")

    def snapshot(self):
        with self.connection() as db:
            return [dict(row) for row in db.execute("SELECT * FROM tasks ORDER BY id")]

    def trace(self):
        with self.connection() as db:
            return [dict(seq=r["seq"], event=r["name"], **json.loads(r["detail"]))
                    for r in db.execute("SELECT * FROM events ORDER BY seq")]

    @staticmethod
    def matches(row, spec):
        fields = json.loads(row["fields"])
        return row["schema"] == spec["schema"] and all(
            key in fields and satisfies(fields[key], value) for key, value in spec["constraints"].items()
        )

    def discover(self, spec, scorer=None, top_k=None, threshold=0.0):
        join = "JOIN tuples USING(id)" if self.representation == "linda" else ""
        with self.connection() as db:
            rows = [dict(row) for row in db.execute(
                f"SELECT tasks.* FROM tasks {join} WHERE status='available' AND schema=? ORDER BY id",
                (spec["schema"],)) if self.matches(row, spec)]
        if scorer and spec["query"] and rows:
            scores = scorer(spec["query"], [row["description"] for row in rows])
            rows = [row for row, score in sorted(zip(rows, scores), key=lambda x: (-x[1], x[0]["id"]))
                    if score >= threshold]
        return [(row["id"], row["version"]) for row in (rows if top_k is None else rows[:top_k])]

    def receipt(self, caller, key):
        with self.connection() as db:
            row = db.execute("SELECT reply FROM receipts WHERE caller=? AND key=?",
                             (caller, key)).fetchone()
        return json.loads(row["reply"]) if row and row["reply"] else None

    def decision(self, caller, key, envelope, proposal=None):
        """Look up a request or persist its verified decision before execution."""
        binding = digest(envelope)
        with self.connection(write=proposal is not None) as db:
            row = db.execute("SELECT * FROM receipts WHERE caller=? AND key=?", (caller, key)).fetchone()
            if row:
                if row["envelope"] != binding:
                    return None, {"status": "KEY_CONFLICT"}
                if row["reply"]:
                    return None, json.loads(row["reply"])
                saved = json.loads(row["specification"])
                if "specification" not in saved:
                    return None, {"status": "STALE_BINDING"}
                return saved, None
            if proposal is not None:
                db.execute("INSERT INTO receipts VALUES(?,?,?,?,NULL)",
                           (caller, key, binding, canonical(proposal)))
        return proposal, None

    def execute(self, caller, key, envelope, specification, *, scorer=None, top_k=None,
                threshold=0.0, accepted=None, fault=None, candidate=None, on_discovery=None, discovery_ids=None):
        accepted = time.monotonic() if accepted is None else accepted
        if specification is None:
            proposal = None
        else:
            proposal = {
                "specification": specification,
                "candidate": list(candidate) if candidate is not None else None,
                "discovery_ids": list(discovery_ids) if discovery_ids is not None else None,
                "deadline": accepted + specification["wait_ms"] / 1000 if specification.get("wait_ms") else None,
            }
        saved, prior = self.decision(caller, key, envelope, proposal)
        if prior is not None:
            return prior
        if saved is None:
            raise ValueError("No durable decision for the request")
        specification, candidate = saved["specification"], saved["candidate"]
        op = specification["operation"]
        deadline = saved["deadline"]
        discovery_ids = saved.get("discovery_ids")
        wait_start = None
        while True:
            candidates = []
            if op in {"rd", "in"}:
                candidates = (self.discover(specification, scorer, top_k, threshold)
                              if candidate is None else [candidate])
                if on_discovery:
                    on_discovery(candidates)
            with self.connection(True) as db:
                row = db.execute("SELECT reply FROM receipts WHERE caller=? AND key=?",
                                 (caller, key)).fetchone()
                if row["reply"]:
                    return json.loads(row["reply"])
                version = db.execute("SELECT version FROM policy").fetchone()[0]
                answer = None
                if envelope["policy_version"] != version:
                    answer = {"status": "STALE_POLICY"}
                elif deadline is not None and time.monotonic() >= deadline:
                    answer = {"status": "TIMEOUT"}
                elif op in TERMINAL:
                    answer = {"status": op.upper()}
                elif op == "out":
                    tid = uuid.uuid5(uuid.NAMESPACE_URL, canonical([caller, key, envelope])).hex
                    self.insert(db, {"id": tid, "schema": specification["schema"],
                                     "fields": specification["payload"],
                                     "description": envelope.get("description", "")})
                    answer = {"status": "SUCCESS", "effect": "publish", "task": tid}
                else:
                    for tid, old_version in candidates:
                        row = db.execute("SELECT * FROM tasks WHERE id=?", (tid,)).fetchone()
                        if not row or row["status"] != "available" or row["version"] != old_version:
                            continue
                        if not self.matches(row, specification):
                            continue
                        if self.representation == "linda" and not db.execute(
                            "SELECT 1 FROM tuples WHERE id=?", (tid,)
                        ).fetchone():
                            continue
                        if op == "in":
                            db.execute("UPDATE tasks SET status='claimed',owner=?,lease_until=?,version=version+1 WHERE id=?",
                                       (caller, time.time() + P["lease_seconds"], tid))
                            if self.representation == "linda":
                                db.execute("DELETE FROM tuples WHERE id=?", (tid,))
                        answer = {"status": "SUCCESS", "effect": EFFECT[op], "task": tid,
                                  "generation": row["generation"], "fields": json.loads(row["fields"])}
                        break
                    if answer is None and (deadline is None or candidate is not None):
                        answer = {"status": "CONFLICT" if candidates else "NO_MATCH"}
                if answer is not None:
                    answer["candidate_ids"] = discovery_ids if discovery_ids is not None else [tid for tid, _ in candidates]
                    answer["wait_seconds"] = 0.0 if wait_start is None else time.monotonic() - wait_start
                    self.event(db, op, caller=caller, key=key, **answer)
                    db.execute("UPDATE receipts SET reply=? WHERE caller=? AND key=?",
                               (canonical(answer), caller, key))
                    if fault == "before_commit":
                        raise InjectedFailure("before_commit")
                    if fault == "process_before_commit":
                        os._exit(71)
            if answer is not None:
                if fault == "after_commit":
                    raise InjectedFailure("after_commit")
                if fault == "process_after_commit":
                    os._exit(72)
                return answer
            if wait_start is None:
                wait_start = time.monotonic()
            time.sleep(max(0, min(P["search_poll_ms"] / 1000, deadline - time.monotonic())))

    def recover(self, now):
        with self.connection(True) as db:
            for row in db.execute("SELECT id,generation FROM tasks WHERE status='claimed' AND lease_until<=?",
                                  (now,)).fetchall():
                db.execute("""UPDATE tasks SET status='available',owner=NULL,lease_until=NULL,
                           version=version+1,generation=generation+1 WHERE id=?""", (row["id"],))
                if self.representation == "linda":
                    db.execute("INSERT INTO tuples VALUES(?)", (row["id"],))
                self.event(db, "recover", task=row["id"], generation=row["generation"] + 1)

    def complete(self, tid, owner, generation, result, now=None):
        now = time.time() if now is None else now
        with self.connection(True) as db:
            changed = db.execute("""UPDATE tasks SET status='completed',result=?,lease_until=NULL,
                                 version=version+1 WHERE id=? AND status='claimed' AND owner=?
                                 AND generation=? AND lease_until>?""",
                                 (canonical(result), tid, owner, generation, now)).rowcount
            self.event(db, "complete", task=tid, caller=owner, generation=generation, accepted=bool(changed))
        return bool(changed)

