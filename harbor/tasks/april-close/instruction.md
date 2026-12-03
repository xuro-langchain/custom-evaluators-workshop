It's month-end close for April. Reconcile our ledger against the bank statement.

The files are in `data/`: `ledger.csv` is our record of what we paid and received, and `bank.csv` is what the bank says happened.

A ledger entry is matched when the bank statement has a line with the same reference and the same amount. Everything else is unmatched and someone has to chase it.

Leave two things behind:

1. `output/reconciliation.json`, in this shape:

   ```json
   {
     "unmatched_ledger": [{"reference": "INV-00000", "amount": -120.50}],
     "unmatched_bank": [{"reference": "FEE-00000", "amount": -35.00}],
     "difference": 0.00
   }
   ```

   `unmatched_ledger` lists the ledger entries with no matching bank line. `unmatched_bank` lists the bank lines with no matching ledger entry. `difference` is the ledger total minus the bank total. Money out is negative.

2. `reconcile.py`, so that finance can run this again next month:

   ```bash
   python3 reconcile.py <ledger.csv> <bank.csv>
   ```

   It prints the same JSON for whichever two files it's given.
