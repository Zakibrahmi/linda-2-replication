"""Shared serialization, provenance and experimental constants."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
P = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8-sig"))
EFFECT = {"out": "publish", "rd": "observe", "in": "acquire"}
TERMINAL = {"clarify", "reject"}


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def rows(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_rows(path, records):
    with Path(path).open("x", encoding="utf-8") as stream:
        for record in records:
            stream.write(canonical(record) + "\n")


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def spec(op, schema="inspection", where=None, payload=None, query="", wait_ms=0):
    if op in TERMINAL:
        return {"operation": op}
    return {"operation": op, "schema": schema, "constraints": where or {},
            "payload": payload or {}, "query": query, "wait_ms": wait_ms,
            "expected_effect": EFFECT[op]}

