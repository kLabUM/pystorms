"""Command line for the dojo.

    python -m dojo describe theta --version 2
    python -m dojo eval --controller dojo/controllers/constant_flow/controller.py \
        --scenario theta --version 2 --levels 1 2 3 --seeds 0 1 2
    python -m dojo ledger
"""
import argparse
import json
import sys

from dojo import ledger
from dojo.harness import DEFAULT_TIMEOUT, evaluate
from dojo.spec import DEFAULT_CONTROL_INTERVAL, SCENARIOS, describe


def _parser():
    parser = argparse.ArgumentParser(prog="python -m dojo", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    show = commands.add_parser("describe", help="print a scenario's specification as JSON")
    show.add_argument("scenario", choices=SCENARIOS)
    show.add_argument("--version", default="1")
    show.add_argument("--level", default="1")

    run = commands.add_parser("eval", help="score a controller and append to the ledger")
    run.add_argument("--controller", required=True, help="path to the controller file")
    run.add_argument("--scenario", required=True, choices=SCENARIOS)
    run.add_argument("--version", default="1")
    run.add_argument("--levels", nargs="+", default=["1"], choices=["1", "2", "3"])
    run.add_argument(
        "--seeds", nargs="+", type=int, default=[0], help="fault seeds for levels 2 and 3"
    )
    run.add_argument("--params", help="JSON file of controller parameters")
    run.add_argument(
        "--interval",
        type=float,
        default=DEFAULT_CONTROL_INTERVAL,
        help="seconds between control decisions",
    )
    run.add_argument("--workers", type=int, help="episodes to run at once")
    run.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help="seconds per episode")
    run.add_argument("--ledger", help="ledger file, default dojo/runs/ledger.jsonl")
    run.add_argument("--note", default="", help="one line describing the experiment")
    run.add_argument("--json", action="store_true", help="print the full result as JSON")

    log = commands.add_parser("ledger", help="list recorded evaluations")
    log.add_argument("--ledger", help="ledger file, default dojo/runs/ledger.jsonl")
    log.add_argument("--tail", type=int, default=20, help="how many entries to show")
    return parser


def _score(value):
    return "failed" if value is None else "{0:.6g}".format(value)


def main(argv=None):
    args = _parser().parse_args(argv)

    if args.command == "describe":
        print(json.dumps(describe(args.scenario, args.version, args.level), indent=2))
        return 0

    if args.command == "ledger":
        for entry in ledger.read(args.ledger)[-args.tail :]:
            print(
                "{time}  {commit}  {scenario} v{version}  {score:>12}  {controller}  {note}".format(
                    time=entry["time"],
                    commit=(entry["commit"] or "-------")[:7] + ("*" if entry["dirty"] else " "),
                    scenario=entry["scenario"],
                    version=entry["version"],
                    score=_score(entry["score"]),
                    controller=entry["controller"],
                    note=entry["note"],
                )
            )
        return 0

    result = evaluate(
        args.controller,
        args.scenario,
        version=args.version,
        levels=args.levels,
        seeds=args.seeds,
        params=args.params,
        control_interval=args.interval,
        workers=args.workers,
        timeout=args.timeout,
        ledger_path=args.ledger,
        note=args.note,
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        for card in result["episodes"]:
            print(
                "level {0}  seed {1!s:>4}  {2:>12}  {3}".format(
                    card["level"],
                    card["seed"],
                    _score(card["score"]),
                    "" if card["status"] == "ok" else card["status"],
                )
            )
            if card["status"] != "ok":
                print(card.get("error", ""), file=sys.stderr)
        print("score {0}".format(_score(result["score"])))
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
