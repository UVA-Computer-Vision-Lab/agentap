"""Run a model on TrackingBench with the Direct protocol: one call per query, two images and the prompt.

A run folder holds `config.yaml` (the model config as run), `responses.jsonl` (every call: the reply text, usage,
the raw response, the parsed answer or the error), `predictions.jsonl` (the answer of each query) and `scores.json`.
Starting the same command again resumes: queries that already have a reply are not asked again, and
`--retry-failed` asks once more the ones whose reply failed or could not be read.
"""
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

from . import backends, data, evaluate, prompts


def load_config(path):
    config = yaml.safe_load(Path(path).read_text())
    if config.get("call") not in backends.CALLS:
        raise ValueError(f"{path}: `call` must be one of {', '.join(backends.CALLS)}")
    if config.get("convention", "pixels") not in prompts.CONVENTIONS:
        raise ValueError(f"{path}: `convention` must be one of {', '.join(prompts.CONVENTIONS)}")
    return config


def ask(query, config):
    """One query: the call, then the parsed answer. A failed call is tried again up to `retries` times (default 3,
    as in the paper); an unreadable reply is not asked again. Errors are recorded, not raised."""
    convention = config.get("convention", "pixels")
    record = {"id": query["id"], "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    start = time.monotonic()
    images, text = [query["reference_image"], query["target_image"]], prompts.prompt(query, convention)
    for attempt in range(1, int(config.get("retries", 3)) + 2):
        try:
            reply = backends.CALLS[config["call"]](images, text, config)
            break
        except Exception as error:
            record["error"] = f"{type(error).__name__}: {error}"
            if attempt > int(config.get("retries", 3)):
                record["seconds"] = round(time.monotonic() - start, 2)
                return record
            time.sleep(2 * attempt)
    record.pop("error", None)
    record.update(text=reply["text"], usage=reply["usage"], raw=reply["raw"])
    try:
        record["answer"] = prompts.parse(reply["text"], query, convention)
    except ValueError as error:                    # an unreadable reply: the query stays unanswered
        record["error"] = f"unreadable reply: {error}"
    record["seconds"] = round(time.monotonic() - start, 2)
    return record


def last_records(path):
    last = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                last[record["id"]] = record
    return last


def run(model, data_root, out, limit=None, concurrency=8, retry_failed=False, skip_missing_images=False, dry_run=False):
    config = load_config(model)
    rows = data.queries(data_root)
    missing = [q for q in rows if not q["images_present"]]
    if missing and not skip_missing_images:
        raise SystemExit(f"{len(missing)} queries have no images on disk. Build the images of the three TAPVid-3D "
                         "sources first (the dataset README explains how), or pass --skip-missing-images to leave them "
                         "out, which scores them as unanswered.")
    # A full run is scored on all 2,000 queries (any left out count as unanswered). A --limit run is a quick check
    # on its first N queries with images, and is scored on those.
    rows = [q for q in rows if q["images_present"]]
    rows = rows[:limit] if limit else rows
    if dry_run:
        query = rows[0]
        print(f"{len(rows)} queries; the first one is {query['id']}")
        print(f"images: {query['reference_image']}, {query['target_image']}")
        print(prompts.prompt(query, config.get("convention", "pixels")))
        return None
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    path = out / "responses.jsonl"
    done = last_records(path)
    todo = [q for q in rows if q["id"] not in done or (retry_failed and "answer" not in done[q["id"]])]
    print(f"{len(rows)} queries: {len(rows) - len(todo)} already asked, {len(todo)} to ask")
    lock = threading.Lock()
    with open(path, "a") as stream, ThreadPoolExecutor(concurrency) as pool:
        futures = [pool.submit(ask, query, config) for query in todo]
        for count, future in enumerate(as_completed(futures), 1):
            record = future.result()
            with lock:
                stream.write(json.dumps(record) + "\n")
                stream.flush()
            if count % 50 == 0 or count == len(futures):
                print(f"{count}/{len(futures)} asked")
    records = last_records(path)
    answers = [records[q["id"]]["answer"] for q in rows if "answer" in records.get(q["id"], {})]
    (out / "predictions.jsonl").write_text("".join(json.dumps(a) + "\n" for a in answers))
    ids = {q["id"] for q in rows}
    truths = [t for t in data.truth(data_root) if not limit or t["id"] in ids]
    scores = evaluate.report(truths, answers, data.queries(data_root))
    (out / "scores.json").write_text(json.dumps(scores, indent=1) + "\n")
    print(json.dumps(scores["overall"]))
    return scores
