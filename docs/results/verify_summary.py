"""Verify the arithmetic of the Item 6 summary; does not run inference."""
import csv
from decimal import Decimal
from pathlib import Path

D = Decimal
summary = Path(__file__).with_name("item6-summary.csv")
with summary.open(encoding="utf-8", newline="") as source:
    rows = list(csv.DictReader(source))
if [row["policy"] for row in rows] != ["RR", "BYSTANDER"]:
    raise SystemExit("Expected exactly RR and BYSTANDER in that order")

rates = []
for row in rows:
    completed, total = (int(row[k]) for k in ("completed", "total_requests"))
    seconds = D(row["elapsed_s"])
    if (completed, total) != (240, 240) or seconds <= 0:
        raise SystemExit(f"Invalid completion count or duration: {row['policy']}")
    rate = D(completed) / seconds
    if abs(rate - D(row["req_s"])) > D("0.00000001"):
        raise SystemExit(f"Throughput mismatch: {row['policy']}")
    rates.append(rate)
    print(f"{row['policy']}: {completed}/{total}, {rate:.9f} req/s")

improvement = (rates[1] / rates[0] - 1) * 100
print(f"Throughput improvement: {improvement:.3f}%")
print("Item 6 arithmetic threshold: PASS" if improvement >= 10 else "Item 6 arithmetic threshold: FAIL")

