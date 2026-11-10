"""Classical parameter search, as a control for the agent loop.

Tunes the parameters of a controller, leaving its code alone, with Optuna's
TPE sampler. It scores candidates exactly as the experiment loop does: the
mean over the training storms of the score relative to uncontrolled.

Needs ``optuna``, which pystorms itself does not depend on.
"""
import json
import pathlib

from dojo import harness, loop, storms

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _suggest(trial, space):
    params = {}
    for name, bounds in space.items():
        if isinstance(bounds[0], (list, tuple)):
            params[name] = [
                trial.suggest_float("{0}[{1}]".format(name, i), low, high)
                for i, (low, high) in enumerate(bounds)
            ]
        else:
            params[name] = trial.suggest_float(name, bounds[0], bounds[1])
    return params


def tune(controller, space, scenario, version, storms_path, budget, seed=0, start=None):
    r"""Search a controller's parameters.

    Parameters
    ----------
    controller : str or pathlib.Path
        the controller file, which is not changed
    space : dict
        maps each parameter to ``[low, high]`` or a list of such pairs
    scenario, version : str
        what to tune on
    storms_path : str or pathlib.Path
        JSON file of training storms
    budget : int
        number of candidates to score
    seed : int
        seed of the sampler
    start : dict, optional
        parameters to score first, so the search never ends below them

    Returns
    -------
    result : dict
        ``best`` relative cost, ``params`` that reached it and the ``history``
        of every candidate's cost
    """
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    controller = pathlib.Path(controller)
    events = storms.load(storms_path)

    reference = {}
    for event in events:
        card = harness.run_episode(loop.UNCONTROLLED, scenario, version=version, event=event)
        reference[event["name"]] = card["score"]

    history = []

    def cost(params):
        episodes = [
            harness.run_episode(controller, scenario, version=version, params=params, event=event)
            for event in events
        ]
        objective, _ = loop.relative_cost(episodes, reference)
        return float("inf") if objective is None else objective

    def objective(trial):
        params = _suggest(trial, space)
        value = cost(params)
        history.append({"params": params, "objective": value})
        return value

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    if start is not None:
        flat = {}
        for name, value in start.items():
            if name not in space:
                continue
            if isinstance(value, list):
                flat.update({"{0}[{1}]".format(name, i): v for i, v in enumerate(value)})
            else:
                flat[name] = value
        study.enqueue_trial(flat)
    study.optimize(objective, n_trials=budget)

    best = min(history, key=lambda item: item["objective"])
    return {"best": best["objective"], "params": best["params"], "history": history}


def search_controller(folder, scenario, version, storms_path, budget, seed=0):
    r"""Search the out of the box version of a controller and record the result.

    Reads ``out_of_box/controller.py``, ``out_of_box/params.json`` and
    ``search_space.json`` in *folder* and writes
    ``search/<scenario>_v<version>.json``.
    """
    folder = pathlib.Path(folder)
    start_dir = folder / "out_of_box"
    if not (start_dir / "controller.py").is_file():
        raise FileNotFoundError(
            "{0} has no out_of_box version yet; start a tuning run first".format(folder)
        )
    result = tune(
        start_dir / "controller.py",
        json.loads((folder / "search_space.json").read_text()),
        scenario,
        version,
        storms_path,
        budget,
        seed=seed,
        start=json.loads((start_dir / "params.json").read_text()),
    )
    out = folder / "search"
    out.mkdir(exist_ok=True)
    record = {
        "params": result["params"],
        "training_relative_cost": result["best"],
        "trials": budget,
        "seed": seed,
        "sampler": "optuna TPE",
    }
    (out / "{0}_v{1}.json".format(scenario, version)).write_text(json.dumps(record, indent=2) + "\n")
    return record
