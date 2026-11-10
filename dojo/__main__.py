"""Command line for the dojo.

    python -m dojo describe theta --version 2
    python -m dojo eval --controller dojo/controllers/constant_flow/controller.py \
        --scenario theta --version 2 --levels 1 2 3 --seeds 0 1 2
    python -m dojo ledger

    python -m dojo start --run pid --controller-dir dojo/controllers/pid \
        --scenario theta --version 2 --storms dojo/events/theta_train.json --budget 25
    python -m dojo experiment --run pid --note "raise the setpoint to 0.7"
    python -m dojo status --run pid
    python -m dojo search --controller-dir dojo/controllers/pid --scenario theta \\
        --version 2 --storms dojo/events/theta_train.json --trials 250
    python -m dojo compare --scenario theta --version 2 \\
        --storms dojo/events/theta_heldout.json --plot comparison.png
"""
import argparse
import json
import sys

from dojo import ledger, loop, storms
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
    run.add_argument("--storms", help="JSON file of storms to run in place of the shipped event")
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

    begin = commands.add_parser("start", help="begin a tuning run")
    begin.add_argument("--run", required=True, help="name of the run")
    begin.add_argument("--controller-dir", required=True)
    begin.add_argument("--scenario", required=True, choices=SCENARIOS)
    begin.add_argument("--version", default="1")
    begin.add_argument("--storms", required=True, help="JSON file of training storms")
    begin.add_argument("--budget", type=int, required=True, help="experiments allowed")

    trial = commands.add_parser(
        "experiment", help="score the controller as it stands; keep it or restore the best"
    )
    trial.add_argument("--run", required=True)
    trial.add_argument("--note", required=True, help="what was changed and why")

    state = commands.add_parser("status", help="show a tuning run")
    state.add_argument("--run", required=True)

    hunt = commands.add_parser(
        "search", help="classical parameter search on a controller's out of the box code"
    )
    hunt.add_argument("--controller-dir", required=True)
    hunt.add_argument("--scenario", required=True, choices=SCENARIOS)
    hunt.add_argument("--version", default="1")
    hunt.add_argument("--storms", required=True, help="JSON file of training storms")
    hunt.add_argument("--trials", type=int, default=250)
    hunt.add_argument("--seed", type=int, default=0)

    versus = commands.add_parser("compare", help="score every controller at every stage of tuning")
    versus.add_argument("--scenario", required=True, choices=SCENARIOS)
    versus.add_argument("--version", default="1")
    versus.add_argument("--storms", required=True, help="JSON file of storms to score on")
    versus.add_argument("--controllers", nargs="+", help="controller folders to include")
    versus.add_argument("--plot", help="write the comparison figure to this file")
    versus.add_argument("--json", dest="json_path", help="write the scores to this file")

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

    if args.command == "start":
        entry = loop.start(
            args.run, args.controller_dir, args.scenario, args.version, args.storms, args.budget
        )
        print(loop.render(entry))
        return 0

    if args.command == "experiment":
        try:
            entry = loop.experiment(args.run, args.note)
        except RuntimeError as error:
            print(error, file=sys.stderr)
            return 2
        print(loop.render(entry))
        return 0

    if args.command == "status":
        state = loop.status(args.run)
        print(
            "run {0}: {1} of {2} experiments used, best relative cost {3:.6g}".format(
                args.run, state["used"], state["run"]["budget"], state["best"]
            )
        )
        for entry in state["experiments"]:
            print(
                "{0:>3}  {1:>12}  {2:<8} {3}".format(
                    entry["index"],
                    "failed" if entry["objective"] is None else "{0:.6g}".format(entry["objective"]),
                    entry["decision"],
                    entry["note"],
                )
            )
        return 0

    if args.command == "search":
        from dojo import search

        record = search.search_controller(
            args.controller_dir, args.scenario, args.version, args.storms, args.trials, args.seed
        )
        print(json.dumps(record, indent=2))
        return 0

    if args.command == "compare":
        from dojo import compare

        result = compare.compare(args.scenario, args.version, args.storms, args.controllers)
        print(compare.table(result))
        if args.json_path:
            with open(args.json_path, "w") as fh:
                json.dump(result, fh, indent=2)
        if args.plot:
            print("figure written to {0}".format(compare.plot(result, args.plot)))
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
        events=storms.load(args.storms) if args.storms else None,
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
                "{0:<12} level {1}  seed {2!s:>4}  {3:>12}  {4}".format(
                    card["event"],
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
