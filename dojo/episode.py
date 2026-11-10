"""Run one episode and write its scorecard to a file.

Started by the harness as ``python -m dojo.episode job.json scorecard.json``.
The scorecard goes to a file because a controller may print to stdout.
"""
import json
import sys
import traceback

from dojo.harness import run_episode


def main(job_file, out_file):
    with open(job_file) as fh:
        job = json.load(fh)
    try:
        card = run_episode(**job)
    except Exception:
        # the scenario itself failed to build
        card = {
            "status": "crash",
            "score": None,
            "scenario": job.get("scenario"),
            "version": job.get("version"),
            "level": job.get("level"),
            "seed": job.get("seed"),
            "event": job["event"]["name"] if job.get("event") else "default",
            "error": traceback.format_exc(limit=6),
        }
    with open(out_file, "w") as fh:
        json.dump(card, fh)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
