# Custom Evaluators

A hands-on workshop on custom evaluators with LangSmith. It is one notebook, and it takes about 60 minutes.

A built-in LLM judge covers a lot. This workshop is about what to do when it does not: when an evaluator needs your own code, your own packages and your own post-processing, or when the thing to grade is the work an agent did and not its answer.

## What it covers

**Part 1. Hybrid evaluators.** Code evaluators that use LangSmith and an LLM together.

1. Write one evaluator that mixes code and an LLM judge: prepare, check, judge, combine
2. Move the judge's prompt to the Prompt Hub, and change what a judge runs with a commit
3. Run the evaluation the usual way with `evaluate()`, and see which machine did the work
4. Run the same functions in a LangSmith sandbox, on demand: a private package, credentials kept out of the job, a retry and a resume
5. Run the same file online, on every trace
6. Turn any judge JSON into feedback with reasoning

**Part 2. Simulation evaluators.** Evaluators that grade the work an agent leaves behind, with [Harbor](https://www.harborframework.com/). This part is a short version of the Harbor workshop, and it uses that workshop's tasks and agent.

## Pre-requisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- A LangSmith workspace with sandboxes turned on
- A key for an endpoint that serves the Anthropic Messages API. This can be Anthropic's own endpoint, the LangSmith LLM Gateway, or your own gateway

The workspace also needs:

- **The credit memo agent, deployed on its Staging environment.** The notebook calls this deployment and reads its traces. The agent is in the [rbc-agents](https://github.com/xuro-langchain/rbc-agents) repo. Follow that repo's README to set it up, then deploy it with `scripts/deploy.sh staging`. Its ID in LangSmith is `credit-memo`, which is the default of `WORKSHOP_AGENT_ID`
- **A workspace secret named `ANTHROPIC_API_KEY`**, with the key for your endpoint. The built-in LLM judge and the online evaluator read the key from this secret

## Setup

```bash
# 1. Install dependencies
uv sync

# 2. Add your keys and settings
cp .env.example .env
# Edit .env and fill it in

# 3. Open the workshop
uv run jupyter lab 01_custom_evaluators.ipynb
```

| Setting | Purpose |
|---|---|
| `LANGSMITH_API_KEY` | Tracing, datasets, experiments, sandboxes and the Prompt Hub |
| `LANGSMITH_WORKSPACE_ID` | Which workspace to use. LangSmith Settings → Workspace |
| `LANGSMITH_ENDPOINT` | The LangSmith API. Change it for a self-hosted or regional instance |
| `LANGSMITH_SERVICE_KEY` | Optional. The sandbox job of section 1.4 then runs as a service key, not as a person |
| `WORKSHOP_AGENT_ID` | The ID of the agent that the workshop calls. The default is `credit-memo` |
| `ANTHROPIC_API_KEY` | The key for the model endpoint |
| `ANTHROPIC_BASE_URL` | The model endpoint. The default is `https://api.anthropic.com` |
| `JUDGE_MODEL` | Optional. The model of the LLM judges, as your endpoint names it |
| `MODEL` | Optional. The model of the agent in Part 2, as `provider:model` |

## Using your own model endpoint

Set `ANTHROPIC_BASE_URL` and `ANTHROPIC_API_KEY` in `.env`, and every model call in the workshop goes to that endpoint. If the endpoint uses its own model names, set `JUDGE_MODEL` and `MODEL` too.

| Where the model is called | How it gets the endpoint and the key |
|---|---|
| The judge, in the notebook (sections 1.1 to 1.3) | From `.env` |
| The judge, in the sandbox job (section 1.4) | The endpoint from `.env`. The sandbox's proxy holds the key and adds it to requests to the endpoint's host |
| The built-in LLM judge (section 1.2) | The endpoint from `.env`, saved with the judge. The key from the workspace secret `ANTHROPIC_API_KEY` |
| The online evaluator (section 1.5) | The endpoint from `.env`, saved in the model configuration `workshop-judge`. The key from the same workspace secret |
| The agent of Part 2 | From `.env`, passed to the agent's sandbox |

The endpoint must meet three conditions:

- **It serves the Anthropic Messages API**, with structured outputs. The judge asks for its verdict as JSON that follows a schema
- **It takes the key in the `x-api-key` header.** The Anthropic SDK and the sandbox's proxy both send it there
- **LangSmith can reach it.** Sections 1.2, 1.4 and 1.5 and Part 2 call the model from LangSmith, not from your machine. An endpoint on a private network works for sections 1.1 and 1.3 only, unless LangSmith runs on the same network

LangSmith saves the endpoint when it first saves the built-in judge and the model configuration. If you change `ANTHROPIC_BASE_URL` later, run the clean-up cell at the end of the notebook and delete the model configuration `workshop-judge` in LangSmith. The notebook then saves them again with the new endpoint.

## What's here

```
├── 01_custom_evaluators.ipynb    the workshop
├── evaluators/
│   └── hybrid_judge.py           the hybrid evaluator of section 1.1, as a file
├── job/
│   ├── memo_evaluation.py        the target and the evaluators of section 1.3, as a file
│   ├── eval_job.py               the runner of section 1.4, as a file
│   └── private_wheel/            a small package that stands in for one from a private index
├── harbor/
│   ├── tasks/                    the four tasks of Part 2
│   ├── agent/                    the agent of Part 2
│   └── utils/                    the LangSmith plugin that Harbor runs with
└── utils/
    └── workshop.py               setup helpers for the notebook
```

The notebook defines the code of Part 1 in its own cells, so you can read and run it there. The three Python files under `evaluators/` and `job/` hold the same functions, because a sandbox and an online evaluator each need the code as a file. If you change a function in the notebook, change it in the file too. `utils/workshop.py` only sets the session up: it finds the agent, attaches evaluators and prints scores.

## Clean up

The last cell of the notebook removes the two online evaluators. Everything the workshop makes in LangSmith has a name that starts with `workshop`, except the Harbor dataset, which is `harbor-workshop-month-end`.
