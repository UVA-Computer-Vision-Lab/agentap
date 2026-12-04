"""agentap download | run"""
import argparse
import sys

from . import run, session


def main(argv=None):
    parser = argparse.ArgumentParser(prog="agentap", description="AgenTAP: run an agent on TrackingBench.")
    commands = parser.add_subparsers(dest="command", required=True)

    get = commands.add_parser("download", help="download the expert candidates from Hugging Face")
    get.add_argument("--dir", default="data/AgenTAP-candidates", help="where to put them (default: data/AgenTAP-candidates)")
    get.add_argument("--revision", help="a dataset commit, to pin the version")

    go = commands.add_parser("run", help="run an agent on TrackingBench")
    go.add_argument("--agent", required=True, help="an agent config, e.g. configs/agents/gpt-6-astra.yaml")
    go.add_argument("--protocol", required=True, choices=run.PROTOCOLS,
                    help="tools: Agentic with tools; agentap: with the expert candidates")
    go.add_argument("--video", action="store_true",
                    help="give the agent the frames between the two images (needs `trackingbench download --video`)")
    go.add_argument("--out", required=True, help="the run folder; the same folder resumes")
    go.add_argument("--data", default="data/TrackingBench", help="the dataset folder")
    go.add_argument("--candidates", default="data/AgenTAP-candidates", help="the candidates folder (agentap protocol)")
    go.add_argument("--limit", type=int, help="only the first N queries, for a quick check")
    go.add_argument("--concurrency", type=int, default=4, help="sessions at a time (default 4)")
    go.add_argument("--retry-failed", action="store_true", help="ask again the queries without an answer")
    go.add_argument("--skip-missing-images", action="store_true",
                    help="leave out queries whose images are not built; they score as unanswered")
    go.add_argument("--dry-run", action="store_true", help="build the first query's workspace and print its prompt")

    args = parser.parse_args(argv)
    if args.command == "download":
        print(run.download_candidates(args.dir, args.revision))
        return
    try:
        run.run(args.agent, args.protocol, args.data, args.out, args.candidates, args.video, args.limit,
                args.concurrency, args.retry_failed, args.skip_missing_images, args.dry_run)
    except session.Halt as error:
        sys.exit(f"agentap: {error}")


if __name__ == "__main__":
    main()
