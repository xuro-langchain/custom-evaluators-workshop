"""The evaluation of the credit memo agent: a target and three evaluators.

These are the functions that sections 1.2 and 1.3 of the notebook define, saved as a file so that a sandbox can run them.
Settings and keys come from the environment.
"""
import os
import socket

import anthropic
from langgraph_sdk import get_sync_client
from langsmith import Client

from hybrid_judge import JudgeUnavailable, ask_judge, code_checks, decide, prepare, sources_of   # Section 1.1.
from private_checks import risk_band as band                                                 # A private package.

# The agent, through the LangGraph SDK. The SDK reads the LangSmith key from the environment.
deployment = get_sync_client(url=os.environ["AGENT_URL"], headers={"X-Tenant-Id": os.environ["LANGSMITH_WORKSPACE_ID"]})

# The judge's model. The client reads ANTHROPIC_API_KEY and ANTHROPIC_BASE_URL from the environment.
judge_model = anthropic.Anthropic(timeout=60.0)

client = Client()
JUDGE_PROMPT = os.environ["JUDGE_PROMPT"]     # The name of the judge's prompt in the Prompt Hub.


def hub_prompt(name: str) -> tuple[str, str, str]:
    """A judge's prompt from the Prompt Hub: the system message, the question, and the commit's hash."""
    prompt = client.pull_prompt_commit(name)
    system, question = [message["kwargs"]["prompt"]["kwargs"]["template"] for message in prompt.manifest["kwargs"]["messages"]]
    return system, question, prompt.commit_hash[:8]


def target(inputs: dict) -> dict:
    """One run on the agent's server. Returns the memo, and what the agent's tools returned."""
    state = deployment.runs.wait(None, "credit_memo", input={"messages": [{"role": "user", "content": inputs["request"]}]})
    return {"structured_response": state.get("structured_response"), "sources": sources_of(state)}


def hybrid(run, example) -> dict:
    """The four steps of section 1.1, with the prompt from the Prompt Hub."""
    prepared = prepare({"outputs": run.outputs})
    if prepared is None:
        return {"results": [{"key": "memo_judge_status", "value": "no_memo"}]}
    checks = code_checks(prepared["memo"])
    system, question, commit = hub_prompt(JUDGE_PROMPT)     # The judge's prompt, from the Prompt Hub. The SDK caches it.
    try:
        verdict = ask_judge(prepared["view"], client=judge_model, system=system, question=question)
        status = "judged"
    except JudgeUnavailable as error:
        verdict, status = None, f"judge_{error.args[0]}"
    scores = decide(checks, verdict, prepared, status)["scores"]
    scores.append({"key": "memo_judge_prompt", "value": f"{JUDGE_PROMPT}:{commit}"})     # Which commit judged.
    return {"results": scores}


def risk_band(run, example) -> dict:
    """A check that lives in a private package."""
    memo = (run.outputs or {}).get("structured_response") or {}
    return {"key": "memo_risk_band", "value": band(memo.get("dscr")), "comment": "From private_checks, a private package."}


def where_it_ran(run, example) -> dict:
    return {"key": "evaluator_ran_on", "value": socket.gethostname()}


EVALUATORS = [hybrid, risk_band, where_it_ran]
