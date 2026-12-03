"""Harbor's LangSmith plugin, with what we want to inspect added to each trial.

Harbor's plugin records a trial's scores and the agent's last message. This one also records:

- `files` on the trial's row: the files that the agent left, as the task's `artifacts` lists them
- the verifier's scores and what it printed, on the `verification-start` step of the trial's trace
- a link from each score to that step, so that the score's "evaluator trace" in LangSmith opens it

It also attaches the dataset to the agent that has the tracing project's name, so the agent's page lists it.

    harbor run ... --plugin utils.langsmith_plugin:WorkshopPlugin --pk dataset_name=...
"""
import asyncio
import os
import pathlib
from urllib.parse import unquote, urlparse

from harbor.trial.hooks import TrialEvent
from harbor_langsmith import LangSmithPlugin


def trial_folder(result) -> pathlib.Path:
    return pathlib.Path(unquote(urlparse(result.trial_uri).path))


def read(path: pathlib.Path) -> str | None:
    return path.read_text() if path.exists() else None


class WorkshopPlugin(LangSmithPlugin):
    def _trial_outputs(self, result) -> dict:
        outputs = super()._trial_outputs(result)
        if result is not None:
            artifacts = trial_folder(result) / "artifacts"
            outputs["files"] = {file.name: file.read_text() for file in sorted(artifacts.rglob("*"))
                                if file.is_file() and file.name != "manifest.json"}
        return outputs

    def _finish_phase_runs(self, result) -> None:
        """As Harbor's plugin does, and the verification step gets the verifier's scores and what it printed."""
        verification = self._phase_run_ids.pop((result.trial_name, TrialEvent.VERIFICATION_START), None)
        self._verification = getattr(self, "_verification", {}) | {result.trial_name: verification}
        super()._finish_phase_runs(result)
        if verification is None or result.verifier is None or result.verifier.finished_at is None:
            return
        outputs = {"scores": result.verifier_result.rewards if result.verifier_result else None,
                   "printed": read(trial_folder(result) / "verifier" / "test-stdout.txt")}
        self._request("PATCH", f"/runs/{verification}", ok_statuses={200, 202, 204},
                      json={"outputs": outputs, "end_time": self._format_time(result.verifier.finished_at)})

    def _create_feedback(self, run_id: str, result) -> None:
        """As Harbor's plugin does, and each score names the verification step as the run that produced it."""
        verification = getattr(self, "_verification", {}).pop(result.trial_name, None)
        source = {"type": "model", "metadata": {"__run": {"run_id": verification}}} if verification else {"type": "api"}
        scores = dict(result.verifier_result.rewards) if result.verifier_result else {}
        for key, score in scores.items():
            self._request("POST", "/feedback", ok_statuses={200, 201, 409}, json={
                "id": self._stable_uuid(run_id, "feedback", key), "run_id": run_id, "key": key, "score": score,
                "feedback_source": source})
        if result.exception_info is not None:
            self._request("POST", "/feedback", ok_statuses={200, 201, 409}, json={
                "id": self._stable_uuid(run_id, "feedback", "harbor_error"), "run_id": run_id, "key": "harbor_error", "score": 1,
                "value": result.exception_info.exception_type, "comment": result.exception_info.exception_message,
                "feedback_source": {"type": "api"}})

    async def on_job_end(self, job_result) -> None:
        await super().on_job_end(job_result)
        try:   # An agent with the project's name exists once the project has traces. If there is none, skip this.
            await asyncio.to_thread(self._attach_dataset)
        except Exception:
            pass

    def _attach_dataset(self) -> None:
        agent = self._request("GET", f"/agents/{os.environ['LANGSMITH_PROJECT']}", ok_statuses={200}).json()
        self._request("POST", "/workspaces/current/taggings", ok_statuses={200, 201, 409}, json={
            "tag_value_id": agent["tag_value_id"], "resource_type": "dataset", "resource_id": self._dataset_id})
