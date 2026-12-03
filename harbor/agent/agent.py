"""The agent under test: a finance-operations agent that does a month-end reconciliation.

Harbor's `--agent langgraph` loads a graph from `langgraph.json` and calls its factory one time for each trial.
The agent runs inside the trial's sandbox, with a real shell and a real file system at /app.
The verifier later reads the files that it leaves there.

`langgraph.json` names two graphs. They are the same agent, with and without the team's guide:

    reconciler             the agent as it is
    reconciler_with_guide  the agent, with AGENTS.md loaded before it starts
"""
import pathlib

from deepagents import create_deep_agent
from deepagents.backends import LocalShellBackend
from langchain.agents.middleware import after_agent
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage

PROMPT = """You do month-end close for a finance team. You work in a shell, in the current directory.

Read the request, do the work, and leave the files that the request asks for. Run what you write before you stop."""

GUIDE = pathlib.Path(__file__).with_name("AGENTS.md")
WORKDIR = "/app"


@after_agent
def answer_in_words(state, runtime):
    """Harbor records the agent's last message as its answer. Keep the words, and drop the model's thinking blocks."""
    last = state["messages"][-1]
    return {"messages": [AIMessage(content=last.text, id=last.id)]}


def build(config, guide: bool):
    settings = config["configurable"]   # Harbor puts `--model` here.
    prompt = PROMPT + ("\n\n" + GUIDE.read_text() if guide else "")
    return create_deep_agent(
        model=init_chat_model(settings["model"], **settings.get("model_kwargs", {})),
        system_prompt=prompt,
        middleware=[answer_in_words],
        # Real paths, not virtual ones: a script that the agent writes must still run when the verifier runs it.
        backend=LocalShellBackend(root_dir=settings.get("workdir", WORKDIR), virtual_mode=False),
    )


def reconciler(config):
    return build(config, guide=False)


def reconciler_with_guide(config):
    return build(config, guide=True)
