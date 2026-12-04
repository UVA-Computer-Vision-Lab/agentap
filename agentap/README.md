# AgenTAP agent

AgenTAP answers a TrackingBench query with an agent that looks at the two images through an image tool, `zoom.py`,
before it answers. Each query is one session of a coding-agent CLI, Codex or Claude Code, in a container that holds
the two images and the tool and has no network. The paper describes the workflow. This package runs it.

| Protocol | `--protocol` | What the agent gets |
| --- | --- | --- |
| Agentic with tools | `tools` | The two images and `zoom.py`. A first answer from overviews, then close checks. |
| AgenTAP | `agentap` | The same, plus the points of RoMa v2 and AllTracker, shown only after the first answer. |
| AgenTAP, full video | `agentap --video` | Also the frames between the two images, and AllTracker's point from the whole video. |

## Setup

You need Linux with [Apptainer](https://apptainer.org/), an API key, and the native binary of the agent CLI. The
binary is mounted read-only into the container, so a Node.js wrapper will not work.

- Codex 0.160.1 for the GPT models. Use the binary from its GitHub release, or the standalone installer's
  `<release>/bin/codex`.
- Claude Code (native installer) for Claude and Inkling 2. Each config pins the version the paper used.

```bash
pip install -e .
trackingbench download            # the queries and images; add --video for the full-video protocol
agentap download                  # the expert candidates, from uva-cv-lab/AgenTAP-candidates
bash agentap/harness/build_sif.sh # the container image: Python with Pillow, NumPy and OpenCV, about 2 minutes
```

The images of three TAPVid-3D sources have to be built locally. The
[dataset card](https://huggingface.co/datasets/uva-cv-lab/TrackingBench#images-of-three-tapvid-3d-sources) explains
how. Until then, `--skip-missing-images` runs the other queries.

## Running

```bash
export OPENAI_API_KEY=...
agentap run --agent configs/agents/gpt-6-astra.yaml --protocol agentap --out runs/gpt-6-astra-agentap
agentap run --agent configs/agents/gpt-6-astra.yaml --protocol tools --out runs/gpt-6-astra-tools
agentap run --agent configs/agents/gpt-6-astra.yaml --protocol agentap --video --out runs/gpt-6-astra-video
```

`--dry-run` builds the first query's workspace and prints its prompt without calling the model. `--limit N` runs the
first N queries. Running the same command again resumes, and `--retry-failed` asks again the queries that have no
answer. `--concurrency` sets how many sessions run at once (4 by default).

| Config | Agent | Endpoint | Key |
| --- | --- | --- | --- |
| `gpt-6-astra.yaml`, `gpt-6.1-sol.yaml` | Codex | OpenAI | `OPENAI_API_KEY` |
| `claude-opus-5.5.yaml`, `claude-fable-5.2.yaml` | Claude Code | Anthropic | `ANTHROPIC_API_KEY` |
| `inkling-2-small.yaml` | Claude Code | Tinker | `TINKER_API_KEY` |
| `inkling-2-mini.yaml` | Claude Code | a local vLLM server (the serve command is in the config) | none |

For other models, copy `openai-compatible.yaml` (Codex) or `anthropic-compatible.yaml` (Claude Code). The fields:

| Field | Meaning |
| --- | --- |
| `agent` | `codex` or `claude_code` |
| `model`, `base_url`, `api_key_env` | The model, its endpoint, and the variable that holds the key (`null` for a local server) |
| `auth` | Claude Code only: `x-api-key` or `bearer` |
| `reasoning_effort` (Codex), `effort` (Claude Code) | The agent's reasoning effort, `high` in the paper |
| `codex_version`, `claude_version` | The run refuses another version of the CLI |
| `codex_bin`, `claude_bin` | The CLI binary, if it is not the one on `PATH` |
| `timeout_s`, `max_model_requests` | Limits per session: 600 s and 40 requests in the paper |
| `candidates` | The candidate files, if not `two_images/romav2.jsonl` and `two_images/alltracker.jsonl` |
| `image` | The container image, if not `agentap/harness/agent-tracker.sif` |

## The sandbox

The container has no network, no capabilities and no access to your home directory. The images and `zoom.py` are
mounted read-only. The CLI sends its model requests to a local port. A broker on the host takes them, checks them,
adds the API key and forwards them. Each request has to name the configured model and effort, and web search and
other server-side tools are refused. The key never enters the container. The candidates sit inside `zoom.py`
encrypted with a key derived from the target image, and only `zoom.py commit` decrypts them.

## Output

A run folder holds:

| File | Content |
| --- | --- |
| `responses.jsonl` | One line per query: the final answer text, token usage and each session's summary |
| `predictions.jsonl`, `scores.json` | The answers and their scores, as `trackingbench evaluate` computes them |
| `sessions/<query>/<n>/` | Each session's raw CLI events, a timestamped trace, every view the agent rendered, and the prompt |
| `harness.json` | The CLI, the image and the harness files the run used. A resumed run refuses to mix versions |
| `broker.jsonl` | Each model request: path and status, without bodies |

## Matching the paper

The prompts, `zoom.py`, the sealed candidates and the frame archives built here are byte-identical to those of the
paper's sessions. We checked every query of the three Inkling 2 Small runs (tools, AgenTAP, AgenTAP on the full
video) and of GPT-6 Astra's AgenTAP run. The one exception is `zoom.py` in GPT-6 Astra's two-image runs, an earlier
version without the frame commands. Its other commands behave the same.
