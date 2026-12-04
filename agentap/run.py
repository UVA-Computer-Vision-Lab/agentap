"""Run an agent on TrackingBench with the Agentic with tools or the AgenTAP protocol.

    tools     the staged workflow without candidates: a first answer from overviews, then close checks
    agentap   the same with the expert candidates (RoMa v2, AllTracker) shown after the first answer

`video=True` gives the agent the frames between the reference and the target, and with AgenTAP the AllTracker
candidate of the whole video. A run folder holds `config.yaml` (the agent config and the protocol as run),
`harness.json` (the CLI, image and harness files it ran with), `responses.jsonl` (one line per query: the final text,
usage, its sessions), `predictions.jsonl`, `scores.json`, `broker.jsonl` (the model requests, without bodies) and
`sessions/` (every session's trajectory). Starting the same command again resumes, and `retry_failed` asks again the
queries without an answer.
"""
import json
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

from trackingbench import data, evaluate, prompts

from . import session, workspace
from .agents import AGENTS

CANDIDATES_REPO = "uva-cv-lab/AgenTAP-candidates"
PROTOCOLS = ("tools", "agentap")
DEFAULT_CANDIDATES = {"romav2": "two_images/romav2.jsonl", "alltracker": "two_images/alltracker.jsonl"}
VIDEO_ALLTRACKER = "full_video/alltracker_hr.jsonl"


def download_candidates(local_dir=None, revision=None):
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(CANDIDATES_REPO, repo_type="dataset", revision=revision, local_dir=local_dir))


def load_config(path):
    config = yaml.safe_load(Path(path).read_text())
    if config.get("agent") not in AGENTS:
        raise ValueError(f"{path}: `agent` must be one of {', '.join(AGENTS)}")
    for key in ("model", "base_url"):
        if not config.get(key):
            raise ValueError(f"{path}: `{key}` is required")
    return config


def candidate_files(config, video):
    """{source: file in the candidates dataset}: the agent config's `candidates` or the defaults, with AllTracker's
    full-video run for the full video."""
    files = {**DEFAULT_CANDIDATES, **(config.get("candidates") or {})}
    if video:
        files["alltracker"] = VIDEO_ALLTRACKER
    return files


def load_candidates(root, files):
    tables = {}
    for source, name in files.items():
        path = Path(root) / name
        if not path.is_file():
            raise SystemExit(f"no {path}; download the candidates first (agentap download --dir {root})")
        tables[source] = {row["id"]: row for row in map(json.loads, path.read_text().splitlines()) if row}
    return tables


def candidates_for(tables, query_id):
    """{source: {x, y, occluded, visibility} or None}, as the sessions in the paper sealed them."""
    out = {}
    for source, table in tables.items():
        row = table.get(query_id)
        out[source] = None if row is None else {"x": row.get("x"), "y": row.get("y"),
                                                "occluded": bool(row.get("occluded")),
                                                "visibility": row.get("visibility")}
    return out


def video_zip(data_root, query):
    return Path(data_root) / "video" / query["source"] / f"{query['clip']}.zip"


def last_records(path):
    last = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                last[record["id"]] = record
    return last


def _answer(record, query):
    """The parsed answer of an answered record, or the reason it has none."""
    try:
        record["answer"] = prompts.parse(record["text"], query, "pixels")
    except ValueError as error:
        record["error"] = f"unreadable answer: {error}"
    return record


def run(agent_config, protocol, data_root, out, candidates_root=None, video=False, limit=None, concurrency=4,
        retry_failed=False, skip_missing_images=False, dry_run=False):
    if protocol not in PROTOCOLS:
        raise ValueError(f"protocol must be one of {', '.join(PROTOCOLS)}")
    config = load_config(agent_config)
    rows = data.queries(data_root)
    missing = [q for q in rows if not q["images_present"]]
    if missing and not skip_missing_images:
        raise SystemExit(f"{len(missing)} queries have no images on disk. Build the images of the three TAPVid-3D "
                         "sources first (the dataset README explains how), or pass --skip-missing-images to leave them "
                         "out, which scores them as unanswered.")
    rows = [q for q in rows if q["images_present"]]
    rows = rows[:limit] if limit else rows
    if video:
        clips = [Path(data_root) / "video" / q["source"] / f"{q['clip']}.zip" for q in rows]
        absent = [c for c in clips if not c.is_file()]
        if absent:
            raise SystemExit(f"{len(absent)} clips have no video archive (e.g. {absent[0]}); the full video needs "
                             "`trackingbench download --video` and, for the three TAPVid-3D sources, the rebuilt clips")
    tables = None
    if protocol == "agentap":
        tables = load_candidates(candidates_root or "data/AgenTAP-candidates", candidate_files(config, video))

    def inputs(query):
        return (query["prompt"], candidates_for(tables, query["id"]) if tables else None,
                video_zip(data_root, query) if video else None)

    if dry_run:                                    # the first query's workspace and prompt, with no call
        query = rows[0]
        with tempfile.TemporaryDirectory() as folder:
            task, candidates, clip = inputs(query)
            names, prompt, receipt = workspace.build(Path(folder) / "work", query, task, config["agent"], candidates,
                                                     clip, int(config.get("max_views", 8)), config.get("stages"))
        print(f"{len(rows)} queries; the first one is {query['id']}")
        print(f"zoom.py sha256 {receipt['zoom_sha256']}, prompt sha256 {receipt['prompt_sha256']}")
        if candidates:
            print("candidates (sealed in zoom.py until the first answer):", json.dumps(candidates))
        print(prompt)
        return None

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stored = {**config, "protocol": protocol, "video": bool(video)}
    if (out / "config.yaml").is_file():
        before = yaml.safe_load((out / "config.yaml").read_text())
        if before != stored:
            raise SystemExit(f"{out} was started with another config or protocol; use a new run folder")
    (out / "config.yaml").write_text(yaml.safe_dump(stored, sort_keys=False))
    path = out / "responses.jsonl"
    done = last_records(path)
    todo = [q for q in rows if q["id"] not in done or (retry_failed and "answer" not in done[q["id"]])]
    print(f"{len(rows)} queries: {len(rows) - len(todo)} already asked, {len(todo)} to ask")
    runner = session.Runner(AGENTS[config["agent"]](config), out, config.get("workdir_root"))
    lock, halted = threading.Lock(), None

    def ask(query):
        task, candidates, clip = inputs(query)
        try:
            record = runner.ask(query, task, candidates, clip)
        except session.Halt:
            raise
        except Exception as error:                 # this query failed; the run goes on
            record = {"id": query["id"], "error": f"{type(error).__name__}: {error}"}
        return _answer(record, query) if record.get("text") else record

    try:
        with open(path, "a") as stream, ThreadPoolExecutor(concurrency) as pool:
            futures = {pool.submit(ask, query): query for query in todo}
            for count, future in enumerate(as_completed(futures), 1):
                try:
                    record = future.result()
                except session.Halt as error:
                    if halted is None:
                        halted = str(error)
                        print(f"the run stopped: {halted}")
                        for other in futures:
                            other.cancel()
                    continue
                with lock:
                    stream.write(json.dumps(record) + "\n")
                    stream.flush()
                if count % 20 == 0 or count == len(futures):
                    print(f"{count}/{len(futures)} asked")
    finally:
        runner.close()
    records = last_records(path)
    answers = [records[q["id"]]["answer"] for q in rows if "answer" in records.get(q["id"], {})]
    (out / "predictions.jsonl").write_text("".join(json.dumps(a) + "\n" for a in answers))
    ids = {q["id"] for q in rows}
    truths = [t for t in data.truth(data_root) if not limit or t["id"] in ids]
    scores = evaluate.report(truths, answers, data.queries(data_root))
    (out / "scores.json").write_text(json.dumps(scores, indent=1) + "\n")
    print(json.dumps(scores["overall"]))
    if halted:
        raise SystemExit(f"stopped early: {halted}. Fix it and run the same command again to resume.")
    return scores
