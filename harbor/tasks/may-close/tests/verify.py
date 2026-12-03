"""The verifier for a month-end close. The agent never sees this file.

It works the right answer out from the month's files, so nothing here is a stored answer.
Then it checks what the agent left behind:

    output_written        output/reconciliation.json exists and is JSON with the three keys
    unmatched_ledger      the ledger entries with no bank line are the right ones
    unmatched_bank        the bank lines with no ledger entry are the right ones
    difference            ledger total minus bank total is right
    script_runs           reconcile.py runs on this month's files and exits cleanly
    script_reproduces     and it prints the right answer for this month
    script_generalises    and it prints the right answer for a month that it has never seen

The reward is the mean of the seven.
"""
import collections
import csv
import json
import os
import pathlib
import subprocess
import sys

WORKDIR = pathlib.Path(os.environ.get("HARBOR_WORKDIR", "/app")).resolve()
LOGS = pathlib.Path(os.environ.get("HARBOR_LOGS", "/logs/verifier"))
HIDDEN = pathlib.Path(__file__).resolve().parent / "hidden"


def amount(text) -> float:
    """An amount as a number. A bank can write money out as (1,250.00)."""
    text = str(text).strip().replace(",", "")
    negative = text.startswith("(") and text.endswith(")")
    return round(-float(text.strip("()")) if negative else float(text), 2)


def entries(path: pathlib.Path) -> collections.Counter:
    """A file's lines as a count of each (reference, amount). One reference can be there two times."""
    with path.open(newline="") as file:
        return collections.Counter((row["reference"].strip().upper(), amount(row["amount"])) for row in csv.DictReader(file))


def reconcile(ledger: pathlib.Path, bank: pathlib.Path) -> dict:
    """The right answer for two files."""
    in_ledger, at_bank = entries(ledger), entries(bank)
    total = lambda counts: sum(value * n for (_, value), n in counts.items())
    return {"unmatched_ledger": in_ledger - at_bank, "unmatched_bank": at_bank - in_ledger,
            "difference": round(total(in_ledger) - total(at_bank), 2)}


def readable(truth: dict) -> dict:
    """The right answer in the shape of the agent's JSON."""
    rows = lambda counts: [{"reference": reference, "amount": value} for (reference, value), n in sorted(counts.items()) for _ in range(n)]
    return {"unmatched_ledger": rows(truth["unmatched_ledger"]), "unmatched_bank": rows(truth["unmatched_bank"]),
            "difference": truth["difference"]}


def listed(items) -> collections.Counter | None:
    """What an answer lists, in the same shape as `entries`. None if the list is not readable."""
    try:
        return collections.Counter((str(item["reference"]).strip().upper(), amount(item["amount"])) for item in items)
    except (KeyError, TypeError, ValueError):
        return None


def agrees(answer, truth: dict) -> dict[str, bool]:
    """For each part of an answer, whether it is right."""
    if not isinstance(answer, dict):
        return {"unmatched_ledger": False, "unmatched_bank": False, "difference": False}
    try:
        difference = abs(float(answer.get("difference")) - truth["difference"]) < 0.005
    except (TypeError, ValueError):
        difference = False
    return {"unmatched_ledger": listed(answer.get("unmatched_ledger")) == truth["unmatched_ledger"],
            "unmatched_bank": listed(answer.get("unmatched_bank")) == truth["unmatched_bank"],
            "difference": difference}


def run_script(ledger: pathlib.Path, bank: pathlib.Path):
    """Run the agent's reconcile.py on two files. Return (it exited cleanly, the JSON it printed or None)."""
    script = WORKDIR / "reconcile.py"
    if not script.exists():
        return False, None
    try:
        done = subprocess.run([sys.executable, str(script), str(ledger), str(bank)], cwd=WORKDIR,
                              capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        return False, None
    try:
        return done.returncode == 0, json.loads(done.stdout)
    except json.JSONDecodeError:
        return done.returncode == 0, None


def main() -> None:
    ledger, bank = WORKDIR / "data/ledger.csv", WORKDIR / "data/bank.csv"
    truth = reconcile(ledger, bank)

    try:
        answer = json.loads((WORKDIR / "output/reconciliation.json").read_text())
    except (OSError, json.JSONDecodeError):
        answer = None
    written = isinstance(answer, dict) and {"unmatched_ledger", "unmatched_bank", "difference"} <= answer.keys()
    filed = agrees(answer, truth)

    ran, printed = run_script(ledger, bank)
    _, unseen = run_script(HIDDEN / "ledger.csv", HIDDEN / "bank.csv")
    unseen_truth = reconcile(HIDDEN / "ledger.csv", HIDDEN / "bank.csv")

    scores = {
        "output_written": written,
        "unmatched_ledger": filed["unmatched_ledger"],
        "unmatched_bank": filed["unmatched_bank"],
        "difference": filed["difference"],
        "script_runs": ran,
        "script_reproduces": all(agrees(printed, truth).values()),
        "script_generalises": all(agrees(unseen, unseen_truth).values()),
    }
    scores = {key: float(value) for key, value in scores.items()}
    scores["reward"] = round(sum(scores.values()) / len(scores), 4)
    LOGS.mkdir(parents=True, exist_ok=True)
    (LOGS / "reward.json").write_text(json.dumps(scores))
    print(json.dumps(scores, indent=2))

    # For each answer that is wrong, print what was expected. Harbor keeps this output with the trial.
    answers = {"output/reconciliation.json": (answer, truth), "reconcile.py on this month": (printed, truth),
               "reconcile.py on the unseen month": (unseen, unseen_truth)}
    for name, (got, expected) in answers.items():
        if not all(agrees(got, expected).values()):
            print(f"\n{name} is wrong.\n  expected: {json.dumps(readable(expected))}\n  got:      {json.dumps(got)}")


if __name__ == "__main__":
    main()
