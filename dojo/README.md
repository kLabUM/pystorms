# The pystorms dojo

A harness for comparing stormwater control algorithms on equal terms. Every
controller is written against one contract, sees the same information, and is
scored by the same code. Each algorithm is then tuned by an AI agent under a
fixed budget, so that algorithms are compared at their best.

New here? Read [START_HERE.md](START_HERE.md). To add an algorithm, read
[ADDING_A_CONTROLLER.md](ADDING_A_CONTROLLER.md).

The dojo sits beside the `pystorms` package and is not installed with it. Run
the commands below from the repository root.

## The contract

A controller is a file that defines a class named `Controller`:

```python
from dojo.contract import Controller as Base


class Controller(Base):
    tier = "A"                      # information the controller needs

    def reset(self, spec, params):  # once, before the event
        self.gain = params["gain"]

    def act(self, observation, time):   # once per control interval
        return [1.0, 1.0]           # one setting per action, or None
```

- `spec` is the scenario description that `python -m dojo describe` prints:
  states, actions with their bounds, units, the event window and the control
  interval.
- `params` is the controller's tunable parameters, a dict read from JSON.
- `observation` is the scenario's observed states. At levels 2 and 3 these are
  the noisy readings. It is all the controller learns during the event: the
  harness never hands it the scenario or the simulator.
- `time` is the simulation clock.
- The settings are held until the next decision. Values outside an action's
  bounds are clipped and counted. A wrong shape or a non-finite value fails
  the episode.

Tiers record what a controller is allowed to know: `A` observed states, `B`
plus a rainfall forecast, `C` plus a system model, `D` plus training episodes.
Only the tier A channel exists so far.

## Scoring a controller

```bash
python -m dojo eval --controller dojo/controllers/constant_flow/controller.py --scenario theta --version 2
```

```bash
python -m dojo eval --controller dojo/controllers/constant_flow/controller.py --scenario theta --version 2 --levels 1 2 3 --seeds 0 1 2 --json
```

One episode runs per level, and at levels 2 and 3 one per fault seed. Each
episode runs in a process of its own with its own cache directory. The score is
the mean of the scenario's cumulative performance over the episodes; lower is
better. If any episode fails, the experiment has no score.

Parameters come from `--params file.json`, or from
`params/<scenario>_v<version>.json` beside the controller when that exists.
`--storms file.json` runs a set of storms in place of the event the scenario
ships with (theta only so far).

Every evaluation appends a line to `dojo/runs/ledger.jsonl`: the commit, a
digest of the harness and scenarios, a digest of the controller, the
parameters, the score and the cost of every episode. List it with:

```bash
python -m dojo ledger
```

## Tuning a controller

A tuning run gives one controller a fixed budget of experiments on a set of
training storms:

```bash
python -m dojo start --run pid_1 --controller-dir dojo/controllers/pid --scenario theta --version 2 --storms dojo/events/theta_train.json --budget 25
```

```bash
python -m dojo experiment --run pid_1 --note "raise the setpoint to 0.7"
```

The tuner, a person or an agent, edits `controller.py` and the parameter file
and then asks for an experiment. The harness scores the edit as the mean cost
over the training storms relative to uncontrolled, keeps it if that beats the
best so far, and puts the best back if it does not. `program.md` holds the
instructions a tuning agent follows, and each controller's `CHARTER.md` says
what the algorithm is and what tuning may change.

`python -m dojo search` tunes parameters only, with Optuna TPE, as a control
for the agent. `python -m dojo compare` scores every controller at every stage
and draws the comparison figure.

## What is here

| Path | Purpose |
| --- | --- |
| `contract.py` | The `Controller` base class and loader |
| `spec.py` | Machine readable scenario description |
| `harness.py` | `run_episode` and `evaluate` |
| `ledger.py` | The append-only experiment ledger |
| `storms.py`, `events/` | Storm events for tuning and for held-out scoring |
| `loop.py`, `program.md` | The experiment loop and the tuning agent's instructions |
| `search.py` | Classical parameter search |
| `compare.py` | Stage-by-stage comparison and its figure |
| `controllers/<name>/` | One algorithm: charter, tuned controller, out-of-box version, search result and experiment log |
| `controllers/uncontrolled` | Reference: assets left at their shipped settings |
| `reference/2.0_tuned` | The pystorms 2.0 constant flow baseline, frozen for the tests |

## Not built yet

- Storms for scenarios other than theta.
- A sealed test set. The held-out storms are a file in this repository that
  tuning agents are asked not to read.
- The forecast channel (tier B) and simulator snapshots for model based
  controllers (tier C).
- Isolation of the controller from the simulator. The controller runs in the
  episode's process, so the contract stops accidental leaks, not a controller
  written to cheat.
- Robust aggregation. One flooding episode adds a penalty of 10^6 per step and
  dominates a mean.
