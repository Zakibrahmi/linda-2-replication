"""Fetch source archives and derive provenance-preserving benchmark inputs."""
from collections import Counter
from datetime import datetime
import gzip
import io
import math
from pathlib import Path
import re
import shutil
import statistics
import urllib.request
import zipfile

from common import file_hash, write_json, write_rows

SOURCES = {
    "intel": "https://db.csail.mit.edu/labdata/data.txt.gz",
    "uci": "https://archive.ics.uci.edu/static/public/224/gas+sensor+array+drift+dataset.zip",
}


def fetch(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        path = directory / ("intel.gz" if name == "intel" else "uci.zip")
        if path.exists():
            continue
        partial = path.with_suffix(path.suffix + ".partial")
        with urllib.request.urlopen(url, timeout=120) as response, partial.open("xb") as out:
            shutil.copyfileobj(response, out)
        partial.rename(path)


def intel(path, rejected):
    # Distinct mote subsets and nonoverlapping calendar windows.
    with gzip.open(path, "rt", encoding="ascii") as stream:
        seen = set()
        for index, line in enumerate(stream, 1):
            parts = line.split()
            try:
                if len(parts) != 8:
                    raise ValueError
                moment = datetime.fromisoformat("T".join(parts[:2]))
                epoch, mote = map(int, parts[2:4])
                temp, humidity, light, voltage = map(float, parts[4:])
                if not (1 <= mote <= 54 and epoch >= 0 and
                        all(math.isfinite(x) for x in (temp, humidity, light, voltage))):
                    raise ValueError
            except ValueError:
                rejected["intel_missing_or_malformed"] += 1
                continue
            split = ("development" if moment < datetime(2004, 3, 10) and mote <= 27 else
                     "evaluation" if moment >= datetime(2004, 3, 12) and mote > 27 else None)
            if split is None:
                rejected["intel_split_gap_or_mote"] += 1
                continue
            block = f"intel-{moment.date()}-{mote}"
            if block in seen:
                rejected["intel_additional_readings_in_block"] += 1
                continue
            seen.add(block)
            yield {"dataset": "intel", "split": split, "block": block, "line": index,
                   "time": moment.isoformat(), "sensor": mote, "value": temp,
                   "humidity": humidity, "light": light, "voltage": voltage}


def batch_members(archive, depth=0):
    for name in sorted(archive.namelist()):
        if re.fullmatch(r"batch\d+\.dat", Path(name).name, re.IGNORECASE):
            with archive.open(name) as stream:
                yield name, stream.read()
        elif depth == 0 and name.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(archive.read(name))) as nested:
                yield from batch_members(nested, depth + 1)


def uci(path, rejected):
    with zipfile.ZipFile(path) as archive:
        batches = list(batch_members(archive))
    seen = set()
    for name, content in batches:
        batch = int(re.search(r"batch(\d+)", name, re.I).group(1))
        if batch in seen:
            raise ValueError(f"Duplicate gas batch {batch}")
        seen.add(batch)
        for index, line in enumerate(content.decode("ascii").splitlines(), 1):
            columns = line.split()
            if not columns:
                continue
            try:
                gas = int(columns[0])
                first = next(float(x.split(":", 1)[1]) for x in columns[1:] if x.startswith("1:"))
                if gas not in range(1, 7) or not math.isfinite(first):
                    raise ValueError
            except (StopIteration, ValueError):
                rejected["uci_missing_or_malformed"] += 1
                continue
            # Retain a sparse sample of records from each batch without assuming time order.
            if index % 10 == 1:
                yield {"dataset": "uci", "split": "development" if batch <= 4 else "evaluation",
                       "block": f"uci-batch-{batch:02}", "batch": batch, "line": index,
                       "gas_class": gas, "value": first}
            else:
                rejected["uci_unsampled"] += 1
    if seen != set(range(1, 11)):
        raise ValueError(f"Expected the 10 source batches, found {sorted(seen)}")


def prepare(intel_path, uci_path, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rejected = Counter()
    records = list(intel(intel_path, rejected)) + list(uci(uci_path, rejected))
    thresholds = {}
    for source in SOURCES:
        development = [row["value"] for row in records
                       if row["dataset"] == source and row["split"] == "development"]
        thresholds[source] = statistics.median(development)
    for row in records:
        high = row["value"] >= thresholds[row["dataset"]]
        if row["dataset"] == "intel":
            row["description"] = ("temperature above development median" if high
                                  else "temperature below development median")
            row["query"] = "elevated heat reading" if high else "cooler temperature reading"
        else:
            row["description"] = ("large gas-sensor response" if high else "small gas-sensor response")
            row["query"] = "strong chemical response" if high else "weak chemical response"
    # Interleave blocks so consecutive experimental scenarios do not come from one batch.
    buckets = {}
    for row in records:
        buckets.setdefault(row["block"], []).append(row)
    records = [row for offset in range(max(map(len, buckets.values())))
               for group in buckets.values() for row in group[offset:offset+1]]
    write_rows(output / "records.jsonl", records)
    write_json(output / "sources.json", {"urls": SOURCES,
               "sha256": {"intel": file_hash(intel_path), "uci": file_hash(uci_path)},
               "development_medians": thresholds, "excluded_or_unsampled": dict(rejected),
               "retained": {f"{source}:{split}": sum(
                   row["dataset"] == source and row["split"] == split for row in records
               ) for source in SOURCES for split in ("development", "evaluation")}})

