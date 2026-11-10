"""Tests for the dojo: seeded faults, the controller contract and the harness."""
import datetime
import json
import pathlib

import numpy as np
import pytest

import pystorms
from dojo import contract, harness, ledger, loop, spec, storms

DOJO = pathlib.Path(__file__).resolve().parent.parent / "dojo"
UNCONTROLLED = DOJO / "controllers" / "uncontrolled" / "controller.py"
# the constant flow controller and parameters of the pystorms 2.0 baselines,
# frozen so the tests do not move when the controllers are tuned
CONSTANT_FLOW = DOJO / "reference" / "2.0_tuned" / "constant_flow.py"
CONSTANT_FLOW_PARAMS = DOJO / "reference" / "2.0_tuned" / "constant_flow_theta_v2.json"
TRAIN_STORMS = DOJO / "events" / "theta_train.json"


def write_controller(tmp_path, body, name="controller.py"):
    path = tmp_path / name
    path.write_text("from dojo.contract import Controller as Base\n\n\n" + body)
    return path


# ------------------------------------------------------------- seeded faults
def faults(env):
    return (
        env.env.drift_rates.tolist(),
        env.env.bias.tolist(),
        env.env.actuator_schedule,
        env.env.sensor_schedule,
    )


def test_seed_repeats_faults_and_noise():
    readings = []
    drawn = []
    for _ in range(2):
        with pystorms.scenarios.theta(level="3", seed=11) as env:
            drawn.append(faults(env))
            for _ in range(50):
                env.step(np.ones(2))
            readings.append(env.state())
    assert drawn[0] == drawn[1]
    assert np.array_equal(readings[0], readings[1])


def test_seed_matches_seeding_numpy_globally():
    with pystorms.scenarios.theta(level="3", seed=5) as env:
        private = faults(env)
    np.random.seed(5)
    with pystorms.scenarios.theta(level="3") as env:
        shared = faults(env)
    assert private == shared


def test_seeded_scenario_leaves_the_global_generator_alone():
    np.random.seed(0)
    expected = np.random.rand()
    np.random.seed(0)
    with pystorms.scenarios.theta(level="3", seed=5) as env:
        env.state()
    assert np.random.rand() == expected


def test_different_seeds_draw_different_faults():
    with pystorms.scenarios.theta(level="3", seed=1) as env:
        first = faults(env)
    with pystorms.scenarios.theta(level="3", seed=2) as env:
        second = faults(env)
    assert first != second


# ------------------------------------------------------------------ contract
def test_load_controller_rejects_a_file_without_a_controller(tmp_path):
    path = tmp_path / "empty.py"
    path.write_text("x = 1\n")
    with pytest.raises(AttributeError):
        contract.load_controller(path)


def test_load_controller_rejects_an_unknown_tier(tmp_path):
    path = write_controller(
        tmp_path,
        "class Controller(Base):\n    tier = 'Z'\n\n    def act(self, observation, time):\n        return None\n",
    )
    with pytest.raises(ValueError):
        contract.load_controller(path)


def test_load_controller_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        contract.load_controller(tmp_path / "nope.py")


# ---------------------------------------------------------------------- spec
def test_describe_is_json_and_names_states_and_actions():
    described = spec.describe("theta", version="2")
    json.dumps(described)
    assert [state["id"] for state in described["states"]] == ["P1", "P2"]
    assert [action["id"] for action in described["actions"]] == ["1", "2"]
    assert all(action["kind"] == "orifice" for action in described["actions"])
    assert described["units"] == {"system": "SI", "flow": "CMS"}
    # version 2 halves the first basin
    assert described["states"][0]["max_depth"] == pytest.approx(1.0)
    assert described["states"][1]["max_depth"] == pytest.approx(2.0)


def test_describe_unknown_scenario():
    with pytest.raises(ValueError):
        spec.describe("omega")


# ------------------------------------------------------------------- harness
def test_uncontrolled_theta_matches_the_published_score():
    card = harness.run_episode(UNCONTROLLED, "theta")
    assert card["status"] == "ok"
    # Table 3 of Rimer et al. (2023)
    assert card["score"] == pytest.approx(1630, abs=1)
    assert card["tier"] == "A"
    assert card["components"]["flow"]["8"]["max"] > 0.5


def test_tuned_baseline_reproduces_its_recorded_cost():
    # the 2.0 optimisation recorded this cost before the scenario's scaling
    # of ten: baseline_controllers/theta/v2/optimal_constant_flows_cost.txt
    constant = harness.run_episode(
        CONSTANT_FLOW, "theta", version="2", params=json.loads(CONSTANT_FLOW_PARAMS.read_text())
    )
    assert constant["score"] == pytest.approx(5433.3, rel=1e-3)


def test_controller_sees_only_the_observation(tmp_path):
    path = write_controller(
        tmp_path,
        "import json\n\n\n"
        "class Controller(Base):\n"
        "    def reset(self, spec, params):\n"
        "        self.seen = []\n"
        "        self.out = params['out']\n"
        "        self.interval = spec['control_interval']\n\n"
        "    def act(self, observation, time):\n"
        "        self.seen.append([type(observation).__name__, observation.shape[0], time.isoformat()])\n"
        "        with open(self.out, 'w') as fh:\n"
        "            json.dump(self.seen, fh)\n"
        "        return [1.0, 1.0]\n",
    )
    out = tmp_path / "seen.json"
    card = harness.run_episode(path, "theta", params={"out": str(out)}, control_interval=600)
    assert card["status"] == "ok"

    seen = json.loads(out.read_text())
    assert card["decisions"] == len(seen)
    assert all(kind == "ndarray" and size == 2 for kind, size, _ in seen)
    # one decision per control interval, starting when the event starts.
    # Decisions fall on the first simulation step at or after each tick of a
    # fixed 600 s grid, so they never run more than a routing step late
    times = [datetime.datetime.fromisoformat(stamp) for _, _, stamp in seen]
    start = datetime.datetime(2018, 2, 25)
    assert times[0] == start
    elapsed = [(stamp - start).total_seconds() for stamp in times]
    assert max(seconds % 600 for seconds in elapsed) < 60
    # every tick of the grid gets exactly one decision
    assert [int(seconds // 600) for seconds in elapsed] == list(range(len(times)))


def test_holding_valves_open_equals_uncontrolled(tmp_path):
    path = write_controller(
        tmp_path,
        "class Controller(Base):\n    def act(self, observation, time):\n        return [1.0, 1.0]\n",
    )
    assert harness.run_episode(path, "theta")["score"] == pytest.approx(1630, abs=1)


def test_out_of_range_actions_are_clipped_and_counted(tmp_path):
    path = write_controller(
        tmp_path,
        "class Controller(Base):\n    def act(self, observation, time):\n        return [7.0, 1.0]\n",
    )
    card = harness.run_episode(path, "theta")
    assert card["status"] == "ok"
    assert card["clipped_actions"] == card["decisions"]
    assert card["score"] == pytest.approx(1630, abs=1)


@pytest.mark.parametrize("returned", ["[1.0]", "[float('nan'), 1.0]", "'open'"])
def test_invalid_actions_fail_the_episode(tmp_path, returned):
    path = write_controller(
        tmp_path,
        "class Controller(Base):\n    def act(self, observation, time):\n        return {0}\n".format(returned),
    )
    card = harness.run_episode(path, "theta")
    assert card["status"] == "invalid_action"
    assert card["score"] is None


def test_a_crashing_controller_is_reported_and_the_simulation_closed(tmp_path):
    path = write_controller(
        tmp_path,
        "class Controller(Base):\n    def act(self, observation, time):\n        raise RuntimeError('boom')\n",
    )
    card = harness.run_episode(path, "theta")
    assert card["status"] == "crash"
    assert "boom" in card["error"]
    # the next scenario can be built in the same process
    assert harness.run_episode(UNCONTROLLED, "theta")["status"] == "ok"


def test_faulted_episode_repeats_with_the_same_seed():
    params = json.loads(CONSTANT_FLOW_PARAMS.read_text())
    scores = [
        harness.run_episode(CONSTANT_FLOW, "theta", version="2", level="3", seed=3, params=params)[
            "score"
        ]
        for _ in range(2)
    ]
    assert scores[0] == scores[1]


# ------------------------------------------------------- evaluate and ledger
def test_evaluate_runs_episodes_in_subprocesses_and_writes_the_ledger(tmp_path):
    book = tmp_path / "ledger.jsonl"
    result = harness.evaluate(
        CONSTANT_FLOW,
        "theta",
        version="2",
        levels=("1", "2"),
        seeds=(0, 1),
        params=CONSTANT_FLOW_PARAMS,
        ledger_path=book,
        note="test",
    )
    assert result["status"] == "ok"
    # level 1 once, level 2 once per seed
    assert [(card["level"], card["seed"]) for card in result["episodes"]] == [
        ("1", None),
        ("2", 0),
        ("2", 1),
    ]
    assert result["score"] == pytest.approx(np.mean([card["score"] for card in result["episodes"]]))
    assert result["params_source"] == "dojo/reference/2.0_tuned/constant_flow_theta_v2.json"

    entries = ledger.read(book)
    assert len(entries) == 1
    entry = entries[0]
    assert entry["score"] == result["score"]
    assert entry["note"] == "test"
    assert entry["controller"] == "dojo/reference/2.0_tuned/constant_flow.py"
    assert len(entry["harness_sha256"]) == 64
    assert len(entry["episodes"]) == 3

    # the ledger only grows
    harness.evaluate(UNCONTROLLED, "theta", ledger_path=book)
    assert len(ledger.read(book)) == 2


def test_evaluate_records_a_failed_experiment(tmp_path):
    path = write_controller(
        tmp_path,
        "class Controller(Base):\n    def act(self, observation, time):\n        return [1.0]\n",
    )
    book = tmp_path / "ledger.jsonl"
    result = harness.evaluate(path, "theta", ledger_path=book)
    assert result["status"] == "invalid_action"
    assert result["score"] is None
    assert ledger.read(book)[0]["score"] is None


def test_evaluate_times_out(tmp_path):
    path = write_controller(
        tmp_path,
        "import time as clock\n\n\n"
        "class Controller(Base):\n    def act(self, observation, time):\n        clock.sleep(60)\n",
    )
    result = harness.evaluate(path, "theta", timeout=3, ledger_path=tmp_path / "ledger.jsonl")
    assert result["status"] == "timeout"


# -------------------------------------------------------------------- storms
def test_storm_replaces_the_rainfall():
    events = {storm["name"]: storm for storm in storms.load(TRAIN_STORMS)}
    design = harness.run_episode(UNCONTROLLED, "theta", version="2", event=events["design"])
    light = harness.run_episode(UNCONTROLLED, "theta", version="2", event=events["light"])
    shipped = harness.run_episode(UNCONTROLLED, "theta", version="2")
    assert design["event"] == "design" and shipped["event"] == "default"
    # the design storm is the rainfall theta ships with
    assert design["score"] == pytest.approx(shipped["score"], rel=1e-6)
    assert light["score"] < 0.2 * design["score"]


def test_storms_are_only_available_where_supported():
    with pytest.raises(NotImplementedError):
        storms.write_network("gamma", {"name": "x", "intensities": [1.0]})


def test_storm_file_is_validated(tmp_path):
    path = tmp_path / "storms.json"
    path.write_text(json.dumps([{"name": "a b", "intensities": [1.0]}]))
    with pytest.raises(ValueError):
        storms.load(path)
    path.write_text(json.dumps([{"name": "a", "intensities": [1.0]}, {"name": "a", "intensities": [2.0]}]))
    with pytest.raises(ValueError):
        storms.load(path)


def test_trace_has_one_row_per_decision(tmp_path):
    trace = tmp_path / "trace.csv"
    card = harness.run_episode(UNCONTROLLED, "theta", trace_path=trace)
    lines = trace.read_text().splitlines()
    assert lines[0] == (
        "time,obs_depthN_P1,obs_depthN_P2,setting_1,setting_2,flow_8,flooding_P1,flooding_P2"
    )
    assert len(lines) == card["decisions"] + 1


# ---------------------------------------------------------------------- loop
RULE = (
    "class Controller(Base):\n"
    "    def reset(self, spec, params):\n"
    "        self.opening = params['opening']\n\n"
    "    def act(self, observation, time):\n"
    "        return [self.opening, self.opening]\n"
)


@pytest.fixture
def run(tmp_path, monkeypatch):
    """A tuning run on a throwaway controller, kept out of dojo/runs."""
    monkeypatch.setattr(loop, "RUNS", tmp_path / "runs")
    folder = tmp_path / "controller"
    (folder / "params").mkdir(parents=True)
    write_controller(folder, RULE)
    params = folder / "params" / "theta_v2.json"
    params.write_text(json.dumps({"opening": 1.0}))
    start = loop.start("trial", folder, "theta", "2", TRAIN_STORMS, budget=2)
    return folder / "controller.py", params, start


def test_start_scores_the_controller_against_uncontrolled(run):
    controller, _, start = run
    # the starting point and the log are copied into the controller folder
    saved = controller.parent / "out_of_box"
    assert json.loads((saved / "params.json").read_text()) == {"opening": 1.0}
    log = (controller.parent / "experiments" / "theta_v2.jsonl").read_text().splitlines()
    assert len(log) == 1 and json.loads(log[0])["note"] == "starting point"
    # valves held open are the uncontrolled network
    assert start["objective"] == pytest.approx(1.0, abs=1e-6)
    assert set(start["storms"]) == {"design", "light", "heavy", "long"}
    assert start["decision"] == "keep"


def test_better_is_kept_worse_is_restored_and_the_budget_ends(run):
    controller, params, _ = run

    # nearly closed valves flood: worse, so the files are put back
    params.write_text(json.dumps({"opening": 0.01}))
    worse = loop.experiment("trial", "nearly closed")
    assert worse["decision"] == "discard"
    assert worse["objective"] > 1.0
    assert json.loads(params.read_text()) == {"opening": 1.0}

    # a controller that fails is discarded too, and the code is restored
    controller.write_text("this is not python")
    failed = loop.experiment("trial", "broken")
    assert failed["decision"] == "discard" and failed["objective"] is None
    assert "class Controller" in controller.read_text()
    assert failed["remaining"] == 0

    with pytest.raises(RuntimeError):
        loop.experiment("trial", "one too many")

    state = loop.status("trial")
    assert state["used"] == 2 and state["best"] == pytest.approx(1.0, abs=1e-6)
    assert [entry["decision"] for entry in state["experiments"]] == ["keep", "discard", "discard"]


def test_an_improvement_becomes_the_new_best(tmp_path, monkeypatch):
    monkeypatch.setattr(loop, "RUNS", tmp_path / "runs")
    folder = tmp_path / "controller"
    (folder / "params").mkdir(parents=True)
    write_controller(folder, RULE)
    params = folder / "params" / "theta_v2.json"

    # start from nearly closed valves, which flood
    params.write_text(json.dumps({"opening": 0.01}))
    start = loop.start("trial", folder, "theta", "2", TRAIN_STORMS, budget=1)
    assert start["objective"] > 1.0

    params.write_text(json.dumps({"opening": 1.0}))
    entry = loop.experiment("trial", "open the valves")
    assert entry["decision"] == "keep"
    assert entry["best"] == pytest.approx(1.0, abs=1e-6)
    assert json.loads(params.read_text()) == {"opening": 1.0}
    best = tmp_path / "runs" / "trial" / "best" / "params.json"
    assert json.loads(best.read_text()) == {"opening": 1.0}


# ------------------------------------------------------------------- compare
def test_compare_scores_each_stage_and_draws_the_figure(run, tmp_path):
    from dojo import compare

    controller, params, _ = run
    # tune by hand: half open valves become the "tuned" stage
    params.write_text(json.dumps({"opening": 0.5}))
    folder = controller.parent
    (folder / "search").mkdir()
    (folder / "search" / "theta_v2.json").write_text(json.dumps({"params": {"opening": 0.8}}))

    root = tmp_path / "controllers"
    root.mkdir()
    folder.rename(root / "rule")
    result = compare.compare("theta", "2", TRAIN_STORMS, controllers=root)

    stages = result["controllers"]["rule"]
    assert set(stages) == {"out_of_box", "search", "tuned"}
    assert stages["out_of_box"]["relative_cost"] == pytest.approx(1.0, abs=1e-6)
    assert set(stages["tuned"]["storms"]) == {"design", "light", "heavy", "long"}
    assert "rule" in compare.table(result)

    pytest.importorskip("matplotlib")
    figure = tmp_path / "figure.png"
    compare.plot(result, figure)
    assert figure.stat().st_size > 0


def test_compare_skips_folders_without_parameters(tmp_path):
    from dojo import compare

    (tmp_path / "empty").mkdir()
    result = compare.compare("theta", "2", TRAIN_STORMS, controllers=tmp_path)
    assert result["controllers"] == {}
