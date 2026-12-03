"""Small helpers for the notebook: find the agent, set up evaluators, score traces now, and print what was scored."""
import os
import time
from collections import Counter
from pathlib import Path

from langgraph_sdk import get_sync_client
from langsmith import Client

PREFIX = "workshop: "          # Every evaluator this workshop makes has a name that starts with this.


def agent_id() -> str:
    """The ID of the LangSmith agent whose Staging deployment the workshop calls. Set WORKSHOP_AGENT_ID to change it."""
    return os.environ.get("WORKSHOP_AGENT_ID", "credit-memo")


def judge_model() -> dict:
    """The model of the built-in LLM judge and of the saved model configuration, from the settings in .env.

    The key is a workspace secret, named here. Its value is not. The endpoint is ANTHROPIC_BASE_URL.
    """
    return {"lc": 1, "type": "constructor", "id": ["langchain", "chat_models", "anthropic", "ChatAnthropic"], "name": "ChatAnthropic",
            "kwargs": {"model": os.environ.get("JUDGE_MODEL", "claude-sonnet-5-5"),
                       "anthropic_api_key": {"lc": 1, "type": "secret", "id": ["ANTHROPIC_API_KEY"]},
                       "anthropic_api_url": os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com")}}


def call(client: Client, method: str, path: str, **kw):
    return client.request_with_retries(method, path, **kw)


# ---------------------------------------------------------------- the agent

def agent_deployment(client: Client) -> tuple[str, str]:
    """The URL of the agent's Staging deployment, and the ID of the tracing project its traces go to."""
    agent = client.agents.retrieve(agent_id(), extra_query={"include": "runtime_bindings"})
    staging = next(e for e in agent.environments if e.environment == "STAGING")
    if not staging.runtime_bindings:
        raise SystemExit(f"The agent '{agent_id()}' has no deployment on Staging.")
    url = call(client, "GET", f"/v2/deployments/{staging.runtime_bindings[0].source_id}").json()["url"]
    return url.rstrip("/"), str(staging.tracer_session_id)


def call_agent(url: str, request: str) -> dict:
    """One run on the deployed agent, from this machine. Returns the agent's final state."""
    agent = get_sync_client(url=url, headers={"X-Tenant-Id": os.environ["LANGSMITH_WORKSPACE_ID"]})
    return agent.runs.wait(None, "credit_memo", input={"messages": [{"role": "user", "content": request}]})


def ensure_dataset(client: Client, name: str, borrowers: list[str]) -> None:
    if client.has_dataset(dataset_name=name):
        return
    dataset = client.create_dataset(name, description="Requests for the credit memo agent, for the evaluations workshop.")
    client.create_examples(dataset_id=dataset.id, examples=[
        {"inputs": {"request": f"Draft the credit memo for borrower {b}."}, "metadata": {"borrower_id": b}} for b in borrowers])


def ensure_hub_prompt(client: Client, name: str, system: str, question: str) -> None:
    """Save a prompt in the Prompt Hub, unless one with this name is there already."""
    from langchain_core.prompts import ChatPromptTemplate
    if not any(p.repo_handle == name for p in client.list_prompts(limit=100, is_public=False, query=name).repos):
        client.push_prompt(name, object=ChatPromptTemplate.from_messages([("system", system), ("human", question)]))


# ---------------------------------------------------------------- evaluators

def ensure_model_config(client: Client, name: str) -> None:
    """Save the judge's model as a model configuration. A code evaluator then asks the gateway for "custom/<name>".

    The gateway reads the endpoint from `base_url`.
    """
    model = judge_model()
    kwargs = {k: v for k, v in model["kwargs"].items() if k != "anthropic_api_url"} | {"base_url": model["kwargs"]["anthropic_api_url"]}
    if not any(s.get("name") == name for s in call(client, "GET", "/api/v1/playground-settings").json()):
        call(client, "POST", "/api/v1/playground-settings", json={"name": name, "settings": model | {"kwargs": kwargs}})


# Each trace is scored once. With no filter, a rule also scores every model call and tool call inside the trace.
TRACES_ONLY = "eq(is_root, true)"


def evaluators(client: Client) -> list[dict]:
    listed = call(client, "GET", "/api/v1/platform/evaluators", params={"limit": 100}).json()["evaluators"]
    return [e for e in listed if e["name"].startswith(PREFIX)]


def rules(client: Client, project_id: str) -> list[dict]:
    page = call(client, "GET", "/api/v2/runs/rules", params={"project_id": project_id, "page_size": 100}).json()
    return [r for r in page["items"] if r["display_name"].startswith(PREFIX)]


def upload_code_evaluator(client: Client, project_id: str, name: str, path: Path, *, advanced: bool = False,
                          dependencies: str = "", rule: dict | None = None) -> str:
    """Store a code evaluator in LangSmith and attach it to the project. An advanced one is built first. Returns its ID."""
    full = PREFIX + name
    code = {"code": Path(path).read_text(), "language": "python", "advanced_features_enabled": advanced}
    if advanced:
        code |= {"dependencies": dependencies, "workspace_secrets_keys": []}
    existing = next((e for e in evaluators(client) if e["name"] == full), None)
    if existing is None:
        created = call(client, "POST", "/api/v1/platform/evaluators", json={"name": full, "type": "code", "code_evaluator": code}).json()
        evaluator_id = (created.get("evaluator") or created)["id"]
    else:
        evaluator_id = existing["id"]
        if existing["code_evaluator"]["code"] != code["code"]:
            call(client, "PATCH", f"/api/v1/platform/evaluators/{evaluator_id}", json={"code_evaluator": code})
    if not any(r["display_name"] == full for r in rules(client, project_id)):
        call(client, "POST", "/api/v1/runs/rules", json={"display_name": full, "session_id": project_id, "sampling_rate": 1, "is_enabled": True,
                                                        "evaluator_id": evaluator_id, "is_tracing_disabled": False, "filter": TRACES_ONLY, **(rule or {})})
    if advanced:
        wait_for_build(client, evaluator_id)
    return evaluator_id


def wait_for_build(client: Client, evaluator_id: str, seconds: int = 420) -> str:
    deadline = time.time() + seconds
    status = None
    while time.time() < deadline:
        evaluator = next(e for e in evaluators(client) if e["id"] == evaluator_id)
        status = evaluator["code_evaluator"].get("evaluator_build_status")
        if status in ("READY", "FAILED"):
            if status == "FAILED":
                print("Build failed:", (evaluator["code_evaluator"].get("evaluator_build_error") or "")[-500:])
            break
        time.sleep(8)
    return status or "unknown"


def attach_llm_judge(client: Client, project_id: str, name: str, prompt: list, schema: dict, mapping: dict) -> None:
    """A built-in LLM judge: a prompt, an output schema, and where each prompt variable comes from in the run."""
    full = PREFIX + name
    if any(r["display_name"] == full for r in rules(client, project_id)):
        return
    judge = {"structured": {"prompt": prompt, "template_format": "mustache", "schema": schema, "model": judge_model(), "variable_mapping": mapping}}
    call(client, "POST", "/api/v1/runs/rules", json={"display_name": full, "session_id": project_id, "sampling_rate": 1, "is_enabled": True,
                                                    "evaluators": [judge], "is_tracing_disabled": False, "filter": TRACES_ONLY})


def judge_prompt_handle(client: Client, name: str) -> str:
    """The Prompt Hub prompt that LangSmith saved for a built-in judge."""
    return next(e for e in evaluators(client) if e["name"] == PREFIX + name)["llm_evaluator"]["prompt_repo_handle"]


def remove(client: Client, project_id: str, names: list[str] | None = None) -> None:
    """Remove this workshop's evaluators and their rules. With no names, all of them."""
    wanted = None if names is None else {PREFIX + n for n in names}
    for rule in rules(client, project_id):
        if wanted is None or rule["display_name"] in wanted:
            call(client, "DELETE", f"/api/v1/runs/rules/{rule['id']}")
    for evaluator in evaluators(client):
        if wanted is None or evaluator["name"] in wanted:
            call(client, "DELETE", f"/api/v1/platform/evaluators/{evaluator['id']}")


# ---------------------------------------------------------------- scoring and reading

def latest_traces(client: Client, project_id: str, count: int, name: str | None = None) -> list:
    runs = client.list_runs(project_id=project_id, is_root=True, limit=40)
    return [r for r in runs if name is None or r.name == name][:count]


def score_now(client: Client, project_id: str, names: list[str], runs: list, keys: list[str], seconds: int = 240) -> list:
    """Ask LangSmith to run these evaluators now, and wait until each of the runs has each of the keys.

    An online evaluator picks new traces up on its own after a short wait. The trigger skips that wait.
    """
    wanted = {PREFIX + n for n in names}
    rule_ids = [r["id"] for r in rules(client, project_id) if r["display_name"] in wanted]
    time.sleep(15)   # A trace takes a few seconds to be ready for an evaluator.
    call(client, "POST", "/api/v1/runs/rules/trigger", json={"rule_ids": rule_ids})
    run_ids = [r.id for r in runs]
    deadline, feedback = time.time() + seconds, []
    while time.time() < deadline:
        feedback = [f for f in client.list_feedback(run_ids=run_ids) if f.key in keys]
        seen = Counter((f.run_id, f.key) for f in feedback)
        if all(seen[(run_id, key)] for run_id in run_ids for key in keys):
            break
        time.sleep(6)
    # A run can be scored more than once. Keep the newest feedback for each key.
    newest = {}
    for item in sorted(feedback, key=lambda f: f.created_at):
        newest[(item.run_id, item.key)] = item
    return list(newest.values())


def show(feedback: list, keys: list[str] | None = None, width: int = 110) -> None:
    """Print feedback rows: the key, the score or the value, and the start of the comment."""
    for item in sorted(feedback, key=lambda f: (str(f.run_id), f.key)):
        if keys and item.key not in keys:
            continue
        result = item.score if item.score is not None else item.value
        error = " (error)" if (item.extra or {}).get("error") else ""
        comment = (item.comment or "").replace("\n", " ")
        if comment:
            print(f"{item.key:28} {str(result)[:26]:26}{error} {comment[:width]}")
        else:
            print(f"{item.key:28} {str(result)[:width + 26]}{error}")


def experiment_rows(client: Client, experiment: str, keys: list[str]) -> None:
    """Print each run of an experiment with the scores named in `keys`."""
    project = client.read_project(project_name=experiment)
    runs = sorted(client.list_runs(project_id=project.id, is_root=True), key=lambda r: (str((r.inputs or {}).get("request")), r.start_time))
    feedback = list(client.list_feedback(run_ids=[r.id for r in runs])) if runs else []
    for run in runs:
        memo = (run.outputs or {}).get("structured_response") or {}
        error = f"  ERROR: {run.error.strip().splitlines()[-1][:80]}" if run.error else ""
        print(f"\n{(run.inputs or {}).get('request')}  ->  {memo.get('recommendation')}, DSCR {memo.get('dscr')}{error}")
        show([f for f in feedback if f.run_id == run.id], keys, width=90)
    print(f"\n{project.url}")
