# TrackingBench

TrackingBench has 2,000 point-correspondence queries from 272 real videos, drawn from 13 point-tracking benchmarks.
Each query gives a reference frame with one marked point and a later target frame. The answer is where that point
is in the target frame, or that it is occluded.

The leaderboard reports three protocols on the same queries. In **Direct**, the model sees the two images and
answers once. In **Agentic with tools**, the model can zoom in and compare regions before it answers. In **AgenTAP**,
the agent also gets candidate points from expert vision models and checks them. This package runs Direct. The two
agentic protocols come with the [`agentap`](../agentap/) package.

## Data

```bash
trackingbench download          # to data/TrackingBench, about 760 MB
trackingbench download --video  # also the frames between reference and target (about 10 GB more), for full-video agents
```

The images of TAPVid-3D Aria Digital Twin, TAPVid-3D Panoptic Studio and DriveTrack cannot be redistributed, so
595 queries ship without them. Build them from your own copy of TAPVid-3D as the
[dataset card](https://huggingface.co/datasets/uva-cv-lab/TrackingBench#images-of-three-tapvid-3d-sources) describes.
Until then, `--skip-missing-images` runs the other queries and counts those 595 as unanswered.

## Running a model

```bash
export OPENAI_API_KEY=...
trackingbench run --model configs/models/gpt-6-astra.yaml --out runs/gpt-6-astra
```

Open models run on a local [vLLM](https://github.com/vllm-project/vllm) server. The `vllm serve` command for each
one is at the top of its config.

```bash
trackingbench run --model configs/models/qwen3.8-27b.yaml --out runs/qwen3.8-27b
```

Use `--dry-run` to print the first prompt without calling the model, and `--limit N` for a quick check on N queries.
Running the same command again resumes the run, and `--retry-failed` asks again the queries whose reply failed.
The run folder ends up with every reply (`responses.jsonl`), the answers (`predictions.jsonl`) and the scores
(`scores.json`, also broken down by domain and by source).

To add a model, copy `configs/models/openai-compatible.yaml`. The fields are:

| Field | Meaning |
| --- | --- |
| `model`, `base_url` | Model name and endpoint |
| `api_key_env` | Environment variable with the API key (`null` for a local server) |
| `call` | `chat_completions` or `responses` |
| `convention` | `pixels`, or `norm1000` for models that point on a 0-1000 grid such as Qwen and Gemma |
| `detail` | Image detail (`high` by default, `original` for native resolution) |
| `timeout` | Seconds to wait for one reply |
| `params` | Passed to the endpoint as is, e.g. `max_tokens`, `temperature`, `reasoning_effort` |

The provided configs use xhigh reasoning for GPT-6 Astra and Qwen3.8, and turn thinking on for Gemma 4.

## Evaluation

Predictions are one JSON object per line, with `x` and `y` in target-image pixels:

```json
{"id": "<query id>", "x": 412.0, "y": 233.5, "occluded": false}
```

```bash
trackingbench evaluate predictions.jsonl
```

AJ (average Jaccard over 1, 2, 4, 8 and 16 px) ranks the leaderboard. We also report APD (position accuracy over the
same thresholds), OA (occlusion accuracy) and EPE (end-point error over visible targets, capped at 32 px). Distances
are measured at the TAP-Vid 256 x 256 scale, and a query with no readable answer counts as wrong.

## Direct results in the paper

| Model | Reasoning | AJ | APD | OA |
| --- | --- | ---: | ---: | ---: |
| GPT-6 Astra | default | 43.18 | 59.37 | 85.45 |
| Gemma-4-31B-it | thinking off | 17.63 | 28.52 | 76.55 |
| Qwen3.8-27B | thinking off | 14.92 | 26.03 | 80.05 |

The paper ran these models with less reasoning than the configs here. To match it, drop `reasoning_effort` from the
GPT-6 Astra config, or set `enable_thinking: false` for Qwen and Gemma.

## Tests

```bash
pip install -e .[test]
pytest tests
```
