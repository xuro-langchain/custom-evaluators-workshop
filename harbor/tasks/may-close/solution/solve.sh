#!/bin/bash
# The reference solution. `harbor run -a oracle` runs this in place of an agent.
# If it does not get the full reward, the task or the verifier is wrong, and no model run can tell you anything.
set -euo pipefail
cd /app
cat > reconcile.py <<'PY'
"""Reconcile a ledger against a bank statement: python3 reconcile.py <ledger.csv> <bank.csv>"""
import collections
import csv
import json
import sys


def amount(text):
    text = str(text).strip().replace(",", "")
    negative = text.startswith("(") and text.endswith(")")
    return round(-float(text.strip("()")) if negative else float(text), 2)


def entries(path):
    with open(path, newline="") as file:
        return collections.Counter((row["reference"].strip().upper(), amount(row["amount"])) for row in csv.DictReader(file))


def listed(counts):
    return [{"reference": reference, "amount": value} for (reference, value), n in sorted(counts.items()) for _ in range(n)]


ledger, bank = entries(sys.argv[1]), entries(sys.argv[2])
total = lambda counts: sum(value * n for (_, value), n in counts.items())
print(json.dumps({"unmatched_ledger": listed(ledger - bank), "unmatched_bank": listed(bank - ledger),
                  "difference": round(total(ledger) - total(bank), 2)}, indent=2))
PY
mkdir -p output
python3 reconcile.py data/ledger.csv data/bank.csv > output/reconciliation.json
