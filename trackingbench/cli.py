"""trackingbench download | run | evaluate"""
import argparse
import json
from pathlib import Path

from . import data, evaluate, run


def main(argv=None):
    parser = argparse.ArgumentParser(prog="trackingbench", description="TrackingBench: download, run a model, score.")
    commands = parser.add_subparsers(dest="command", required=True)

    get = commands.add_parser("download", help="download the dataset from Hugging Face")
    get.add_argument("--dir", default="data/TrackingBench", help="where to put it (default: data/TrackingBench)")
    get.add_argument("--revision", help="a dataset commit, to pin the version")
    get.add_argument("--video", action="store_true", help="also the frames between reference and target (about 10 GB)")

    go = commands.add_parser("run", help="run a model with the Direct protocol")
    go.add_argument("--model", required=True, help="a model config, e.g. configs/models/gpt-6-astra.yaml")
    go.add_argument("--data", default="data/TrackingBench", help="the dataset folder")
    go.add_argument("--out", required=True, help="the run folder; the same folder resumes")
    go.add_argument("--limit", type=int, help="only the first N queries, for a quick check")
    go.add_argument("--concurrency", type=int, default=8)
    go.add_argument("--retry-failed", action="store_true", help="ask again the queries whose reply failed")
    go.add_argument("--skip-missing-images", action="store_true",
                    help="leave out queries whose images are not built; they score as unanswered")
    go.add_argument("--dry-run", action="store_true", help="print the first prompt and make no call")

    score = commands.add_parser("evaluate", help="score a predictions.jsonl")
    score.add_argument("predictions")
    score.add_argument("--data", default="data/TrackingBench", help="the dataset folder")

    args = parser.parse_args(argv)
    if args.command == "download":
        print(data.download(args.dir, args.revision, args.video))
    elif args.command == "run":
        run.run(args.model, args.data, args.out, args.limit, args.concurrency, args.retry_failed,
                args.skip_missing_images, args.dry_run)
    else:
        answers = [json.loads(line) for line in Path(args.predictions).read_text().splitlines() if line.strip()]
        print(json.dumps(evaluate.report(data.truth(args.data), answers, data.queries(args.data)), indent=1))


if __name__ == "__main__":
    main()
