# The pystorms dojo

A harness for comparing stormwater control algorithms on equal terms. Every
controller is written against one contract, sees the same information, and is
scored by the same code. This is the first piece of the plan to tune each
algorithm with AI agents and then compare them at their best.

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

Every evaluation appends a line to `dojo/runs/ledger.jsonl`: the commit, a
digest of the harness and scenarios, a digest of the controller, the
parameters, the score and the cost of every episode. List it with:

```bash
python -m dojo ledger
```

## What is here

| Path | Purpose |
| --- | --- |
| `contract.py` | The `Controller` base class and loader |
| `spec.py` | Machine readable scenario description |
| `harness.py` | `run_episode` and `evaluate` |
| `ledger.py` | The append-only experiment ledger |
| `controllers/uncontrolled` | Reference: assets left at their shipped settings |
| `controllers/constant_flow` | 2.0 baseline, with the tuned theta parameters |
| `controllers/equal_filling` | 2.0 baseline, with the tuned theta parameters |

## Not built yet

- More than one storm per scenario, with a sealed test set. Until then every
  score is for the single event each scenario ships with.
- The forecast channel (tier B) and simulator snapshots for model based
  controllers (tier C).
- Isolation of the controller from the simulator. The controller runs in the
  episode's process, so the contract stops accidental leaks, not a controller
  written to cheat.
- Robust aggregation. One flooding episode adds a penalty of 10^6 per step and
  dominates a mean over seeds.
