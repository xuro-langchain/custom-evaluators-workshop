"""Runs the evaluation inside a sandbox:  python3 eval_job.py <dataset> <experiment>

These are the two functions that section 1.4 of the notebook defines, saved as a file so that a sandbox can run them.
"""
import os
import pathlib
import sys

from langsmith import Client, evaluate

from memo_evaluation import EVALUATORS, target        # The same functions as in section 1.3.

client = Client()


def finished_examples(experiment: str) -> set[str]:
    """The examples that already have a run with no error in the experiment."""
    runs = client.list_runs(project_name=experiment, is_root=True)
    return {str(run.reference_example_id) for run in runs if not run.error}


def run_resumable(dataset: str, experiment: str) -> int:
    """Run the evaluation, but only on the examples that are not finished. Return how many are still unfinished."""
    examples = list(client.list_examples(dataset_name=dataset))
    if not client.has_project(experiment):
        client.create_project(experiment, reference_dataset_id=client.read_dataset(dataset_name=dataset).id)
    # Pass 1 runs what is not finished, so it resumes a job that stopped. Pass 2 retries what failed in pass 1.
    for attempt in (1, 2):
        finished = finished_examples(experiment)
        pending = [example for example in examples if str(example.id) not in finished]
        print(f"PASS {attempt}: {len(finished)} finished, {len(pending)} to run", flush=True)
        if not pending:
            break
        evaluate(target, data=pending, experiment=experiment, evaluators=EVALUATORS, max_concurrency=3, client=client)
        client.flush()
    return len(examples) - len(finished_examples(experiment))


# For the workshop's retry demonstration only: the first attempt at one borrower fails on purpose.
FAIL_ONCE, MARK = os.environ.get("FAIL_ONCE", ""), pathlib.Path("failed_once.mark")
if FAIL_ONCE:
    real_target = target

    def target(inputs: dict) -> dict:
        if FAIL_ONCE in inputs["request"] and not MARK.exists():
            MARK.write_text("x")
            raise RuntimeError(f"A failure made on purpose, to show the retry: {FAIL_ONCE}")
        return real_target(inputs)


if __name__ == "__main__":
    dataset, experiment = sys.argv[1], sys.argv[2]
    unfinished = run_resumable(dataset, experiment)
    print(f"EXPERIMENT={experiment} UNFINISHED={unfinished}")
    sys.exit(0 if unfinished == 0 else 1)
