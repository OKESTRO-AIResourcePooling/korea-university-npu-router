"""Seal authorized Item 6 input, or create a synthetic offline-only fixture."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

NAMES = ("requests.jsonl", "arrival_trace.jsonl")


def write_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def validate_pair(workload, arrivals):
    if len(workload) != 240 or len(arrivals) != 240:
        raise SystemExit("Expected exactly 240 requests and arrival rows")
    ids = set()
    for index, (request, arrival) in enumerate(zip(workload, arrivals)):
        sid = request.get("sample_id")
        if not isinstance(sid, (str, int)) or sid in ids:
            raise SystemExit(f"Invalid or duplicate sample ID at index {index}")
        ids.add(sid)
        if sid != arrival.get("sample_id") or index != arrival.get("index"):
            raise SystemExit(f"Trace alignment mismatch at index {index}")
        if abs(float(arrival["offset_s"]) - index / 1.1) > .001:
            raise SystemExit(f"Invalid planned offset at index {index}")
        messages = request.get("messages")
        if not isinstance(messages, list) or not messages or any(
            not isinstance(m, dict) or not isinstance(m.get("content"), str)
            or not isinstance(m.get("role"), str) for m in messages
        ):
            raise SystemExit(f"Invalid text messages at index {index}")
    for start in range(0, 240, 20):
        observed = Counter(r["max_tokens"] for r in workload[start:start + 20])
        if observed != {128: 16, 1024: 4}:
            raise SystemExit(f"Token cap mix mismatch in group {start // 20 + 1}")


def read_rows(path):
    return [json.loads(row) for row in path.read_text(encoding="utf-8-sig").splitlines() if row.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify-and-seal", "make-offline-fixture"))
    parser.add_argument("--dir", type=Path, required=True)
    args = parser.parse_args()
    fixture = args.mode == "make-offline-fixture"
    root = args.dir.resolve()
    manifest = root / "trace-checksums.json"
    if manifest.exists():
        raise SystemExit("Manifest already exists; use a separate run directory")
    if fixture:
        root.mkdir(parents=True, exist_ok=True)
        if any((root / name).exists() for name in NAMES):
            raise SystemExit("Will not overwrite existing input")
        write_rows(root / NAMES[0], (
            {"sample_id": f"fixture-{i:03}", "messages": [{"role": "user", "content": f"Offline fixture {i}"}],
             "max_tokens": 128 if i % 20 < 16 else 1024} for i in range(240)
        ))
        write_rows(root / NAMES[1], (
            {"sample_id": f"fixture-{i:03}", "index": i, "offset_s": round(i/1.1, 6)}
            for i in range(240)
        ))
    workloads, arrivals = (read_rows(root / name) for name in NAMES)
    validate_pair(workloads, arrivals)
    entries = [{"Name": name, "Hash": hashlib.sha256((root / name).read_bytes()).hexdigest()} for name in NAMES]
    with manifest.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump({"input_kind": "offline_fixture" if fixture else "operator_supplied",
                   "files": entries}, handle, indent=2)
        handle.write("\n")
    print(f"Prepared {len(workloads)} rows. Network was not used.")


if __name__ == "__main__":
    main()

