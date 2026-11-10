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

from dojo import ledger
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
        "event": "default",
        "control_interval": float(control_interval),
    }
    started = clock.perf_counter()
    env = scenario_class(scenario)(version=version, level=level, seed=seed)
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
    return card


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
            "event": "default",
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
    workers=None,
    timeout=DEFAULT_TIMEOUT,
    ledger_path=None,
    note="",
):
    r"""Score a controller on a scenario and record the result.

    One episode is run per level, and at levels 2 and 3 one per seed. The
    score is the mean over the episodes; lower is better.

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
    for level in levels:
        for seed in [None] if str(level) == "1" else list(seeds):
            jobs.append(
                {
                    "controller": str(controller),
                    "scenario": scenario,
                    "version": str(version),
                    "level": str(level),
                    "seed": seed,
                    "params": params,
                    "control_interval": float(control_interval),
                }
            )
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
