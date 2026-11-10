"""The evaluation harness.

``run_episode`` drives one event in the current process. ``evaluate`` runs a
set of episodes, each in a process of its own, averages their scores and
writes the result to the ledger. Controllers are scored here and nowhere else.
"""
import concurrent.futures
import copy
import datetime
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time as clock
import traceback

import numpy as np

from dojo import ledger, storms
from dojo.contract import file_sha256, load_controller
from dojo.spec import DEFAULT_CONTROL_INTERVAL, scenario_class, spec_from_env

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

# seconds an episode may take before it is abandoned
DEFAULT_TIMEOUT = 1800.0


class InvalidAction(ValueError):
    """The controller returned something that cannot be applied."""


def _check_actions(raw, spec):
    r"""Validate what a controller returned.

    Returns the settings to apply, clipped to their bounds, and how many of
    them had to be clipped. None passes through: it leaves the assets alone.
    """
    if raw is None:
        return None, 0

    try:
        actions = np.asarray(raw, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        raise InvalidAction("actions are not numeric: {0!r}".format(raw))

    if actions.shape != (len(spec["actions"]),):
        raise InvalidAction(
            "expected {0} actions, got {1}".format(len(spec["actions"]), actions.size)
        )
    if not np.all(np.isfinite(actions)):
        raise InvalidAction("actions are not finite: {0}".format(actions.tolist()))

    low = np.array([action["low"] for action in spec["actions"]])
    high = np.array([action["high"] for action in spec["actions"]])
    clipped = np.clip(actions, low, high)
    return clipped, int(np.sum(clipped != actions))


def _components(data_log):
    r"""Summarise the logged series behind the score.

    For every logged quantity: its peak, its final value and its integral over
    the event (in the quantity's unit times seconds, so a flooding rate
    integrates to a volume).
    """
    times = data_log.get("simulation_time", [])
    if len(times) > 1:
        seconds = np.array([t.timestamp() for t in times])
        dt = np.diff(seconds, prepend=seconds[0])
    else:
        dt = None

    summary = {}
    for attribute, series in data_log.items():
        if attribute in ("performance_measure", "simulation_time"):
            continue
        for element, values in series.items():
            try:
                values = np.asarray(values, dtype=float)
            except (TypeError, ValueError):
                continue
            if values.ndim != 1 or values.size == 0:
                continue
            entry = {"max": float(values.max()), "final": float(values[-1])}
            if dt is not None and dt.size == values.size:
                entry["integral"] = float(np.sum(values * dt))
            summary.setdefault(attribute, {})[str(element)] = entry
    return summary


def run_episode(
    controller,
    scenario,
    version="1",
    level="1",
    seed=None,
    params=None,
    control_interval=DEFAULT_CONTROL_INTERVAL,
    event=None,
    trace_path=None,
):
    r"""Run one event with one controller in this process.

    Parameters
    ----------
    controller : str or pathlib.Path
        path to the controller file
    scenario : str
        scenario name
    version, level : str
        scenario version and difficulty level
    seed : int, optional
        seeds the faults of levels 2 and 3
    params : dict, optional
        the controller's tunable parameters
    control_interval : float
        seconds of simulated time between control decisions. The settings are
        held in between
    event : dict, optional
        a storm, ``{"name": str, "intensities": [...]}``, to run in place of
        the event the scenario ships with. See :mod:`dojo.storms`
    trace_path : str or pathlib.Path, optional
        write a CSV with one row per decision: the observation, the settings
        chosen and the true value of every performance target

    Returns
    -------
    scorecard : dict
        ``status`` is ``"ok"`` and ``score`` the scenario's cumulative
        performance (lower is better), or ``status`` names the failure and
        ``score`` is None
    """
    card = {
        "status": "ok",
        "score": None,
        "scenario": scenario,
        "version": str(version),
        "level": str(level),
        "seed": seed,
        "event": event["name"] if event else "default",
        "control_interval": float(control_interval),
    }
    started = clock.perf_counter()
    env = _build(scenario, version, level, seed, event)
    trace = []
    try:
        spec = spec_from_env(env, control_interval)
        agent = load_controller(controller)
        card["tier"] = agent.tier
        agent.reset(copy.deepcopy(spec), copy.deepcopy(dict(params or {})))

        interval = datetime.timedelta(seconds=float(control_interval))
        next_decision = env.env.sim.start_time
        actions = None
        steps = decisions = clipped = 0
        thinking = []

        done = False
        while not done:
            now = env.env._getCurrentSimulationDateTime()
            if now >= next_decision:
                observation = env.state()
                tick = clock.perf_counter()
                raw = agent.act(observation.copy(), now)
                thinking.append(clock.perf_counter() - tick)
                actions, n_clipped = _check_actions(raw, spec)
                clipped += n_clipped
                decisions += 1
                if trace_path is not None:
                    trace.append(_trace_row(env, now, observation, actions))
                while next_decision <= now:
                    next_decision += interval
            done = env.step(actions)
            steps += 1

        card["score"] = float(env.performance())
        card["steps"] = steps
        card["decisions"] = decisions
        card["clipped_actions"] = clipped
        card["controller_seconds"] = {
            "total": float(np.sum(thinking)),
            "max": float(np.max(thinking)),
        }
        card["components"] = _components(env.data_log)
    except InvalidAction as error:
        card["status"] = "invalid_action"
        card["error"] = str(error)
    except Exception:
        card["status"] = "crash"
        card["error"] = traceback.format_exc(limit=6)
    finally:
        env.terminate()
        card["wall_seconds"] = clock.perf_counter() - started
        if trace_path is not None and trace:
            _write_trace(trace_path, env, trace)
    return card


def _build(scenario, version, level, seed, event):
    r"""Build the scenario, driven by *event* when one is given."""
    cls = scenario_class(scenario)
    if event is None:
        return cls(version=version, level=level, seed=seed)

    # the scenario asks its module for the network, so hand it the storm's.
    # Version 2 rewrites are then applied on top of it as usual
    network = storms.write_network(scenario, event)
    module = sys.modules[cls.__module__]
    original = module.load_network
    module.load_network = lambda name: network
    try:
        return cls(version=version, level=level, seed=seed)
    finally:
        module.load_network = original


def _trace_row(env, now, observation, actions):
    targets = [
        float(env.env.methods[entry[1]](entry[0])) for entry in env.config["performance_targets"]
    ]
    settings = [float("nan")] * len(env.config["action_space"]) if actions is None else actions
    return [now.isoformat()] + list(map(float, observation)) + list(map(float, settings)) + targets


def _write_trace(path, env, rows):
    header = (
        ["time"]
        + ["obs_{0}_{1}".format(entry[1], entry[0]) for entry in env.config["states"]]
        + ["setting_{0}".format(ID) for ID in env.config["action_space"]]
        + ["{0}_{1}".format(entry[1], entry[0]) for entry in env.config["performance_targets"]]
    )
    with open(path, "w") as fh:
        fh.write(",".join(header) + "\n")
        for row in rows:
            fh.write(row[0] + "," + ",".join("{0:.5g}".format(v) for v in row[1:]) + "\n")


def _episode_in_subprocess(job, timeout):
    r"""Run one episode in a process of its own and return its scorecard.

    SWMM allows one open simulation per process, and each process needs its
    own cache directory for the files SWMM writes.
    """
    with tempfile.TemporaryDirectory(prefix="dojo_") as scratch:
        scratch = pathlib.Path(scratch)
        job_file = scratch / "job.json"
        out_file = scratch / "scorecard.json"
        job_file.write_text(json.dumps(job))

        environ = dict(os.environ)
        environ["PYSTORMS_CACHE"] = str(scratch / "cache")
        environ["PYTHONPATH"] = os.pathsep.join(
            [str(REPO_ROOT)] + [p for p in [environ.get("PYTHONPATH")] if p]
        )

        failed = {
            "score": None,
            "scenario": job["scenario"],
            "version": job["version"],
            "level": job["level"],
            "seed": job["seed"],
            "event": job["event"]["name"] if job.get("event") else "default",
        }
        try:
            done = subprocess.run(
                [sys.executable, "-m", "dojo.episode", str(job_file), str(out_file)],
                cwd=str(REPO_ROOT),
                env=environ,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return dict(failed, status="timeout", error="exceeded {0} s".format(timeout))

        if not out_file.exists():
            tail = (done.stderr or done.stdout or "")[-2000:]
            return dict(
                failed,
                status="crash",
                error="episode process exited with code {0}\n{1}".format(done.returncode, tail),
            )
        return json.loads(out_file.read_text())


def evaluate(
    controller,
    scenario,
    version="1",
    levels=("1",),
    seeds=(0,),
    params=None,
    control_interval=DEFAULT_CONTROL_INTERVAL,
    events=None,
    trace_dir=None,
    workers=None,
    timeout=DEFAULT_TIMEOUT,
    ledger_path=None,
    note="",
):
    r"""Score a controller on a scenario and record the result.

    One episode is run per storm and level, and at levels 2 and 3 one per
    seed. The score is the mean over the episodes; lower is better.

    Parameters
    ----------
    controller : str or pathlib.Path
        path to the controller file
    scenario : str
        scenario name
    version : str
        scenario version
    levels : sequence of str
        difficulty levels to run
    seeds : sequence of int
        fault seeds used at levels 2 and 3. Level 1 is deterministic and runs
        once
    params : dict or str or pathlib.Path, optional
        the controller's parameters, or a JSON file holding them. Left as
        None, ``params/<scenario>_v<version>.json`` beside the controller is
        used when it exists
    control_interval : float
        seconds of simulated time between control decisions
    events : sequence of dict, optional
        storms to run in place of the event the scenario ships with
    trace_dir : str or pathlib.Path, optional
        write one decision trace per episode into this directory
    workers : int, optional
        episodes to run at once. Defaults to the number of episodes, capped
        at the number of processors
    timeout : float
        seconds an episode may take
    ledger_path : str or pathlib.Path, optional
        where to append the result. Defaults to ``dojo/runs/ledger.jsonl``
    note : str
        a line describing the experiment, kept in the ledger

    Returns
    -------
    result : dict
        ``score`` (None unless every episode succeeded), ``status`` and the
        scorecards of the ``episodes``
    """
    controller = pathlib.Path(controller).resolve()
    scenario_class(scenario)
    params, params_source = _resolve_params(controller, scenario, version, params)

    jobs = []
    for event in list(events) if events else [None]:
        for level in levels:
            for seed in [None] if str(level) == "1" else list(seeds):
                job = {
                    "controller": str(controller),
                    "scenario": scenario,
                    "version": str(version),
                    "level": str(level),
                    "seed": seed,
                    "params": params,
                    "control_interval": float(control_interval),
                    "event": event,
                }
                if trace_dir is not None:
                    name = "trace_{0}_L{1}{2}.csv".format(
                        event["name"] if event else "default",
                        level,
                        "" if seed is None else "_s{0}".format(seed),
                    )
                    job["trace_path"] = str(pathlib.Path(trace_dir).resolve() / name)
                jobs.append(job)
    if not jobs:
        raise ValueError("nothing to run: no levels given")

    started = clock.perf_counter()
    workers = workers or min(len(jobs), os.cpu_count() or 1)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        episodes = list(pool.map(lambda job: _episode_in_subprocess(job, timeout), jobs))

    failures = [card["status"] for card in episodes if card["status"] != "ok"]
    result = {
        "status": "ok" if not failures else failures[0],
        "score": None if failures else float(np.mean([card["score"] for card in episodes])),
        "scenario": scenario,
        "version": str(version),
        "controller": _relative(controller),
        "controller_sha256": file_sha256(controller),
        "params": params,
        "params_source": params_source,
        "control_interval": float(control_interval),
        "note": note,
        "wall_seconds": clock.perf_counter() - started,
        "episodes": episodes,
    }
    ledger.append(result, ledger_path)
    return result


def _relative(path):
    try:
        return str(pathlib.Path(path).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _resolve_params(controller, scenario, version, params):
    r"""Return the parameter dict and where it came from."""
    if isinstance(params, dict):
        return params, "inline"
    if params is not None:
        path = pathlib.Path(params).resolve()
        return json.loads(path.read_text()), _relative(path)

    default = controller.parent / "params" / "{0}_v{1}.json".format(scenario, version)
    if default.is_file():
        return json.loads(default.read_text()), _relative(default)
    return {}, None
