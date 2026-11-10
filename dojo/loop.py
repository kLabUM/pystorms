"""The experiment loop.

A run tunes one controller on one scenario over a set of training storms. The
tuner, a person or an agent, edits the controller file and its parameters and
then asks for an experiment. The harness scores the edit, keeps it if it beats
the best so far and puts the best back if it does not, and stops counting when
the budget is spent. The tuner never decides what is kept.

A run lives in ``dojo/runs/<name>``:

    run.json            what is being tuned, on what, with what budget
    reference.json      the uncontrolled score of every storm
    experiments.jsonl   one line per experiment, in order
    ledger.jsonl        the harness ledger for the run
    best/               the controller and parameters that are currently best
    history/NNN/        every experiment's controller, parameters and traces

Run folders are not tracked by git. After every experiment the harness copies
what is worth keeping into the controller's own folder, which is tracked:

    out_of_box/                       the controller as the run started
    experiments/<scenario>_v<n>.jsonl the experiment log
"""
import json
import pathlib
import shutil

from dojo import harness, storms

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
RUNS = REPO_ROOT / "dojo" / "runs"
UNCONTROLLED = REPO_ROOT / "dojo" / "controllers" / "uncontrolled" / "controller.py"

# seconds one episode of an experiment may take
EPISODE_TIMEOUT = 300.0


def _run_dir(name):
    return RUNS / name


def _load(name):
    config = _run_dir(name) / "run.json"
    if not config.is_file():
        raise FileNotFoundError("no run called {0!r}; start one first".format(name))
    return json.loads(config.read_text())


def _files(config):
    r"""The two files a tuner may edit."""
    folder = REPO_ROOT / config["controller_dir"]
    return (
        folder / "controller.py",
        folder / "params" / "{0}_v{1}.json".format(config["scenario"], config["version"]),
    )


def experiments(name):
    r"""Return the run's experiments, oldest first."""
    path = _run_dir(name) / "experiments.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def relative_cost(episodes, reference):
    r"""Mean over storms of a controller's score over the uncontrolled score.

    1 is the uncontrolled network, lower is better, 0 is a perfect event.

    Returns the mean and the per storm breakdown, or ``(None, breakdown)``
    when an episode failed.
    """
    breakdown = {}
    for card in episodes:
        entry = {"status": card["status"], "score": card["score"]}
        if card["status"] == "ok":
            entry["relative"] = card["score"] / max(reference[card["event"]], 1e-9)
            for attribute, series in card.get("components", {}).items():
                if attribute == "flow":
                    entry["peak_flow"] = max(item["max"] for item in series.values())
                if attribute == "flooding":
                    entry["flood_volume"] = sum(item.get("integral", 0.0) for item in series.values())
        else:
            entry["error"] = card.get("error", "")
        breakdown[card["event"]] = entry

    if any(entry["status"] != "ok" for entry in breakdown.values()):
        return None, breakdown
    return sum(entry["relative"] for entry in breakdown.values()) / len(breakdown), breakdown


def _evaluate(config, name, index, note):
    controller, params = _files(config)
    history = _run_dir(name) / "history" / "{0:03d}".format(index)
    history.mkdir(parents=True, exist_ok=True)
    shutil.copy2(controller, history / "controller.py")
    shutil.copy2(params, history / "params.json")

    result = harness.evaluate(
        controller,
        config["scenario"],
        version=config["version"],
        events=storms.load(REPO_ROOT / config["storms"]),
        params=params,
        trace_dir=history,
        timeout=EPISODE_TIMEOUT,
        ledger_path=_run_dir(name) / "ledger.jsonl",
        note="{0} #{1}: {2}".format(name, index, note),
    )
    reference = json.loads((_run_dir(name) / "reference.json").read_text())
    objective, breakdown = relative_cost(result["episodes"], reference)
    return objective, breakdown, history


def _record(name, entry):
    with open(_run_dir(name) / "experiments.jsonl", "a") as fh:
        fh.write(json.dumps(entry) + "\n")


def _keep(config, name):
    best = _run_dir(name) / "best"
    best.mkdir(exist_ok=True)
    controller, params = _files(config)
    shutil.copy2(controller, best / "controller.py")
    shutil.copy2(params, best / "params.json")


def _restore(config, name):
    best = _run_dir(name) / "best"
    controller, params = _files(config)
    shutil.copy2(best / "controller.py", controller)
    shutil.copy2(best / "params.json", params)


def _publish(config, name):
    r"""Copy the starting point and the experiment log into the controller folder."""
    folder = REPO_ROOT / config["controller_dir"]
    first = _run_dir(name) / "history" / "000"
    target = folder / "out_of_box"
    target.mkdir(exist_ok=True)
    shutil.copy2(first / "controller.py", target / "controller.py")
    shutil.copy2(first / "params.json", target / "params.json")

    logs = folder / "experiments"
    logs.mkdir(exist_ok=True)
    keep = ("index", "note", "objective", "decision", "best", "storms")
    with open(logs / "{0}_v{1}.jsonl".format(config["scenario"], config["version"]), "w") as fh:
        for entry in experiments(name):
            fh.write(json.dumps({key: entry[key] for key in keep if key in entry}) + "\n")


def start(name, controller_dir, scenario, version, storms_path, budget):
    r"""Begin a run: score the uncontrolled network and the controller as it stands.

    Parameters
    ----------
    name : str
        name of the run
    controller_dir : str
        folder holding ``controller.py`` and ``params/<scenario>_v<version>.json``,
        relative to the repository root
    scenario, version : str
        what to tune on
    storms_path : str
        JSON file of training storms, relative to the repository root
    budget : int
        how many experiments the tuner gets after the starting point

    Returns
    -------
    entry : dict
        experiment 0, the starting point
    """
    folder = _run_dir(name)
    if (folder / "run.json").exists():
        raise FileExistsError("a run called {0!r} already exists".format(name))
    folder.mkdir(parents=True)
    config = {
        "name": name,
        "controller_dir": str(controller_dir),
        "scenario": scenario,
        "version": str(version),
        "storms": str(storms_path),
        "budget": int(budget),
    }
    (folder / "run.json").write_text(json.dumps(config, indent=2) + "\n")

    events = storms.load(REPO_ROOT / config["storms"])
    reference = harness.evaluate(
        UNCONTROLLED,
        scenario,
        version=version,
        events=events,
        timeout=EPISODE_TIMEOUT,
        ledger_path=folder / "ledger.jsonl",
        note="{0}: uncontrolled reference".format(name),
    )
    if reference["status"] != "ok":
        raise RuntimeError("the uncontrolled reference failed: {0}".format(reference["status"]))
    (folder / "reference.json").write_text(
        json.dumps({card["event"]: card["score"] for card in reference["episodes"]}, indent=2) + "\n"
    )

    objective, breakdown, history = _evaluate(config, name, 0, "starting point")
    if objective is None:
        raise RuntimeError("the starting controller failed: {0}".format(breakdown))
    _keep(config, name)
    entry = {
        "index": 0,
        "note": "starting point",
        "objective": objective,
        "decision": "keep",
        "best": objective,
        "storms": breakdown,
        "history": harness._relative(history),
    }
    _record(name, entry)
    _publish(config, name)
    return entry


def experiment(name, note):
    r"""Score the controller as it stands and keep it or put the best back.

    Parameters
    ----------
    name : str
        name of the run
    note : str
        what was changed and why

    Returns
    -------
    entry : dict
        the experiment, with ``decision`` ``"keep"`` or ``"discard"`` and how
        many experiments remain
    """
    config = _load(name)
    done = experiments(name)
    used = len(done) - 1
    if used >= config["budget"]:
        raise RuntimeError(
            "the budget of {0} experiments is spent; the best controller has "
            "been left in place".format(config["budget"])
        )

    best = min(entry["best"] for entry in done)
    index = len(done)
    objective, breakdown, history = _evaluate(config, name, index, note)

    improved = objective is not None and objective < best
    if improved:
        _keep(config, name)
    else:
        _restore(config, name)

    entry = {
        "index": index,
        "note": note,
        "objective": objective,
        "decision": "keep" if improved else "discard",
        "best": objective if improved else best,
        "remaining": config["budget"] - index,
        "storms": breakdown,
        "history": harness._relative(history),
    }
    _record(name, entry)
    _publish(config, name)
    return entry


def status(name):
    r"""Return the run's configuration and its experiments so far."""
    config = _load(name)
    done = experiments(name)
    return {
        "run": config,
        "used": len(done) - 1,
        "remaining": config["budget"] - (len(done) - 1),
        "best": min(entry["best"] for entry in done),
        "experiments": done,
    }


def render(entry):
    r"""Format an experiment for the terminal."""
    lines = [
        "experiment {0}: {1}".format(entry["index"], entry["note"]),
        "{0:<14}{1:>12}{2:>10}{3:>11}{4:>13}".format(
            "storm", "score", "relative", "peak flow", "flood volume"
        ),
    ]
    for storm, item in entry["storms"].items():
        if item["status"] != "ok":
            lines.append("{0:<14}{1}".format(storm, item["status"]))
            lines.append(item.get("error", ""))
            continue
        lines.append(
            "{0:<14}{1:>12.6g}{2:>10.4g}{3:>11.3f}{4:>13.1f}".format(
                storm,
                item["score"],
                item["relative"],
                item.get("peak_flow", float("nan")),
                item.get("flood_volume", float("nan")),
            )
        )
    objective = "failed" if entry["objective"] is None else "{0:.6g}".format(entry["objective"])
    lines.append("relative cost {0} (1 = uncontrolled, lower is better)".format(objective))
    lines.append("decision: {0}    best so far {1:.6g}".format(entry["decision"], entry["best"]))
    if "remaining" in entry:
        lines.append("experiments remaining: {0}".format(entry["remaining"]))
    lines.append("traces: {0}".format(entry["history"]))
    return "\n".join(lines)
