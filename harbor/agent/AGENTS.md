# Notes from the finance ops team

- Treat `reconcile.py` as the deliverable. We run it ourselves next month, on whatever the ledger system and the bank export then, so it has to work on files you haven't seen.
- Clean both files the same way before you compare them. They come from different systems, and the same payment can be written differently in each.
- Match line for line. A reference usually appears once in a file, but not always.
- Test before you finish. Make a second pair of files with the messiest cases you can think of, run the script on them, and check the answer by hand.
